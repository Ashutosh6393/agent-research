import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from agent_research.reliability.effects import ReplayStore
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption
from agent_research.workers.postgres import PostgresResearchWorker
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]
from test_report_review import SEATS, WRONG, ReviewedModel  # type: ignore[missing-import]
from test_research_actions import (  # type: ignore[missing-import]
    ASSESS, DOCUMENT, QUESTION, FixedPages, FixedSearch, documents_for,
)

PRICE = "The Basic plan costs 5 euros per seat each month."
SHORT = "The Basic plan costs 5 euros."
READER = "reader@example.com"


class Desk:
    """One owner, their API client, and a worker that can be replaced at any time."""

    def __init__(self, owned_store, drafts, *, actions=False, **options):
        self.engine, self.store, self.owner, _ = owned_store
        self.actions = actions
        questions = ("seats",) if actions else ("price",)
        self.model = ReviewedModel([DOCUMENT, ASSESS] if actions else [], drafts, questions=questions, **options)
        self.search, self.pages, self.sender = FixedSearch(), FixedPages(), None
        self.app = create_app(
            settings=Settings(_env_file=None), research_store=self.store,  # type: ignore[unexpected-keyword]
            authenticate={"owner": self.owner, "stranger": uuid4()}.get, submission_limit=LocalSubmissionLimit())
        self.app.state.recipient_allowed = self.allowed
        self.documents = self.app.state.documents = documents_for(self.owner)
        self.api = TestClient(self.app)
        self.job = None

    def allowed(self, owner, recipient):
        return owner == self.owner and recipient == READER

    def submit(self, *, key="job", **fields):
        reply = self.api.post("/api/v1/research", json={"query": QUESTION} | fields,
                              headers={"Authorization": "Bearer owner", "Idempotency-Key": key})
        if reply.status_code == 202:
            self.job = reply.json()["job_id"]
        return reply

    def work(self):
        return PostgresResearchWorker(self.store, search=self.search, extractor=self.pages, model=self.model,
                                      quality_review=self.model, documents=self.documents,
                                      research_actions=self.actions).run_once()

    def get(self, path="", *, token="owner"):
        return self.api.get(f"/api/v1/research/{self.job}{path}", headers={"Authorization": f"Bearer {token}"})

    def status(self):
        return self.get().json()["status"]

    def decide(self, decision, version=1, *, token="owner", **fields):
        return self.api.post(f"/api/v1/research/{self.job}/review", headers={"Authorization": f"Bearer {token}"},
                             json={"decision": decision, "draft_version": version} | fields)

    def cancel(self):
        return self.api.post(f"/api/v1/research/{self.job}/cancel", headers={"Authorization": "Bearer owner"})

    def deliver(self, sender, **options):
        from agent_research.workers.delivery import DeliveryWorker

        return DeliveryWorker(self.store, sender=sender, recipient_allowed=self.allowed,
                              **{"documents": self.documents} | options).run_once()

    def sql(self, statement):
        with self.engine.begin() as connection:
            return connection.execute(text(statement))

    def expire_claim(self):
        self.sql("UPDATE research_runs SET lease_until = now() - interval '1 second'")

    def count(self, table):
        return self.sql(f"SELECT count(*) FROM {table}").scalar_one()

    def findings(self, path):
        return [row["statement"] for row in self.get(path).json()["report"]["data"]["key_findings"]]


def outbox(**options):
    from agent_research.tools.delivery import LocalOutbox

    return LocalOutbox(**options)


def error(reply):
    return reply.status_code, reply.json()["error"]["code"]


def paused(owned_store, drafts=None, *, fields=None, **options):
    desk = Desk(owned_store, drafts or [[PRICE]], **options)
    assert desk.submit(**(fields or {"require_approval": True})).status_code == 202
    assert desk.work() and desk.status() == "awaiting_approval"
    return desk


def test_job_waits_without_a_worker_and_publishes_after_approval(owned_store):
    desk = paused(owned_store)
    assert desk.work() is False
    view = desk.get().json()
    assert view["current_stage"] == "approval" and view["error"] is None
    assert view["review"]["draft_version"] == 1 and "delivery" not in view
    assert desk.get("/report").status_code == 404
    draft = desk.get("/draft").json()
    assert (draft["draft_version"], draft["edits_applied"]) == (1, None)
    assert desk.findings("/draft") == [PRICE] and len(draft["sources"]) == len(draft["citations"]) == 1
    reply = desk.decide("approve")
    assert reply.status_code == 200 and reply.json()["status"] == "completed"
    assert desk.findings("/report") == [PRICE]
    assert desk.get().json()["current_stage"] == "finished"


def test_jobs_without_approval_are_unchanged(owned_store):
    desk = Desk(owned_store, [[PRICE]])
    desk.submit()
    assert desk.work() and desk.status() == "completed"
    assert not {"review", "delivery"} & desk.get().json().keys()
    assert desk.get("/draft").status_code == 404
    assert error(desk.decide("approve")) == (409, "not_awaiting_approval")


@pytest.mark.parametrize("actions,first,second", [(False, PRICE, SHORT), (True, SEATS, "The field team needs 12.")])
def test_edited_version_needs_its_own_approval_and_is_sent_once(owned_store, actions, first, second):
    desk = paused(owned_store, [[first], [second]], actions=actions, fields={"deliver_to": READER})
    sender = outbox()
    assert desk.deliver(sender) is False
    assert desk.decide("request_edits", notes="Make it shorter.").json()["status"] == "running"
    before = len(desk.model.schemas)
    # The next worker is a new object with no memory of the first one.
    assert desk.work() and desk.status() == "awaiting_approval"
    assert desk.model.schemas[before:] == ["ReportDraft", "ClaimReviews"]
    assert desk.model.draft_tasks[-1]["edit_notes"] == "Make it shorter."
    assert desk.deliver(sender) is False and sender.sent == []
    assert error(desk.decide("approve", 1)) == (409, "stale_draft")
    assert desk.get("/draft").json()["edits_applied"] is True
    assert desk.decide("approve", 2).json()["status"] == "completed"
    assert desk.findings("/report") == [second]
    assert desk.deliver(sender) is True and desk.deliver(sender) is False
    assert [(row.recipient, second in row.body) for row in sender.sent] == [(READER, True)]
    assert desk.get().json()["delivery"] == {"status": "sent"}
    assert READER not in json.dumps(desk.model.draft_tasks)


def test_repeated_decision_applies_once_and_a_different_one_is_refused(owned_store):
    desk = paused(owned_store, fields={"deliver_to": READER})
    first, second = desk.decide("approve"), desk.decide("approve")
    assert first.status_code == second.status_code == 200 and first.json() == second.json()
    assert desk.count("research_reports") == desk.count("report_deliveries") == 1
    assert error(desk.decide("reject")) == (409, "review_already_decided")
    assert desk.status() == "completed"


@pytest.mark.parametrize("round_number", range(3))
def test_racing_decisions_have_one_winner(owned_store, round_number):
    desk = paused(owned_store, fields={"deliver_to": READER})
    calls = [lambda: desk.decide("approve"), lambda: desk.decide("reject"),
             lambda: desk.decide("request_edits", notes="Shorter."), desk.cancel]
    calls = calls[round_number:] + calls[:round_number]
    with ThreadPoolExecutor(4) as pool:
        codes = [reply.status_code for reply in pool.map(lambda call: call(), calls)]
    assert all(code in {200, 202, 409} for code in codes) and codes.count(200) <= 1
    status, sent = desk.status(), desk.count("report_deliveries")
    assert status in {"completed", "rejected", "running", "canceled"}
    assert sent == desk.count("research_reports") == int(status == "completed")
    assert desk.sql("SELECT count(*) FROM report_reviews WHERE decision IS NOT NULL").scalar_one() == 1


def test_cancel_and_reject_end_the_job_without_a_report(owned_store):
    desk = paused(owned_store, [[PRICE], [PRICE]])
    assert desk.cancel().status_code == 202 and desk.status() == "canceled"
    assert error(desk.decide("approve")) == (409, "not_awaiting_approval")
    assert desk.submit(key="second", deliver_to=READER).status_code == 202 and desk.work()
    assert desk.decide("reject").json()["status"] == "rejected"
    assert desk.get("/report").status_code == 404
    assert desk.count("research_reports") == desk.count("report_deliveries") == 0
    assert desk.get().json()["error"] is None


@pytest.mark.parametrize("worker_first", [True, False])
def test_wait_expires_after_seven_days(owned_store, worker_first):
    desk = paused(owned_store)
    row = desk.sql("SELECT expires_at - created_at FROM report_reviews").scalar_one()
    assert row == timedelta(days=7)
    desk.sql("UPDATE report_reviews SET expires_at = now() - interval '1 second'")
    if worker_first:
        assert desk.work() is False
        assert desk.status() == "expired"
    assert error(desk.decide("approve")) == (409, "approval_expired")
    assert desk.status() == "expired" and desk.count("research_reports") == 0


def test_another_caller_cannot_see_or_decide(owned_store):
    desk = paused(owned_store)
    assert desk.get("/draft", token="stranger").status_code == 404
    assert desk.decide("approve", token="stranger").status_code == 404
    assert desk.decide("approve", token="unknown").status_code == 401
    assert desk.status() == "awaiting_approval"


def test_invalid_reviews_are_refused(owned_store):
    desk = paused(owned_store)
    for decision, version, fields in (
        ("request_edits", 1, {}), ("request_edits", 1, {"notes": "  "}), ("request_edits", 1, {"notes": "x" * 2001}),
        ("approve", 1, {"notes": "Fine"}), ("publish", 1, {}), ("approve", 0, {}),
    ):
        assert error(desk.decide(decision, version, **fields)) == (422, "invalid_request")
    assert error(desk.decide("approve", 9)) == (409, "stale_draft")
    assert desk.decide("request_edits", notes="x" * 70_000).status_code == 413
    assert desk.status() == "awaiting_approval"


@pytest.mark.parametrize("saved", [False, True])
def test_crash_around_the_pause_keeps_one_draft(owned_store, monkeypatch, saved):
    pause = ExecutionJournal.pause
    crashes = [1]

    def crash(self, *args, **kwargs):
        if saved or not crashes:
            pause(self, *args, **kwargs)
        if crashes:
            crashes.pop()
            raise RecoverableInterruption()

    monkeypatch.setattr(ExecutionJournal, "pause", crash)
    desk = Desk(owned_store, [[PRICE]])
    desk.submit(require_approval=True)
    assert desk.work() and desk.status() == ("awaiting_approval" if saved else "running")
    calls = len(desk.model.schemas)
    desk.expire_claim()
    assert desk.work() is not saved
    assert desk.status() == "awaiting_approval" and desk.count("report_reviews") == 1
    assert len(desk.model.schemas) == calls


@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize("actions,first,second", [(False, PRICE, SHORT), (True, SEATS, "The field team needs 12.")])
def test_crash_during_an_edit_repeats_no_call(owned_store, monkeypatch, number, actions, first, second):
    desk = paused(owned_store, [[first], [second]], actions=actions)
    desk.decide("request_edits", notes="Make it shorter.")
    save, seen = ReplayStore.record_usage, []

    def interrupted(self, *args):
        save(self, *args)
        seen.append(1)
        if len(seen) == number:
            raise RecoverableInterruption()

    monkeypatch.setattr(ReplayStore, "record_usage", interrupted)
    before = len(desk.model.schemas)
    assert desk.work() and desk.status() == "running"
    desk.expire_claim()
    assert desk.work() and desk.status() == "awaiting_approval"
    assert len(desk.model.schemas) - before == 2
    assert desk.findings("/draft") == [second] and desk.count("report_reviews") == 2


@pytest.mark.parametrize("budget,options", [("0.50", {"broken_reviews": range(2, 9)}), ("0.20", {})])
def test_failed_edit_returns_the_earlier_draft(owned_store, budget, options):
    desk = paused(owned_store, [[PRICE], [SHORT]], fields={"require_approval": True, "max_budget_usd": budget},
                  **options)
    desk.decide("request_edits", notes="Make it shorter.")
    assert desk.work() and desk.status() == "awaiting_approval"
    draft = desk.get("/draft").json()
    assert (draft["draft_version"], draft["edits_applied"]) == (2, False)
    assert desk.findings("/draft") == [PRICE]
    assert desk.decide("approve", 2).json()["status"] == "completed"


def test_new_edit_works_after_one_that_stopped_midway(owned_store):
    # Without a reviewer, a failed draft call stops the draft step itself.
    desk = Desk(owned_store, [[PRICE], [None], [SHORT]])

    def work():
        return PostgresResearchWorker(desk.store, search=desk.search, extractor=desk.pages, model=desk.model).run_once()

    desk.submit(require_approval=True)
    assert work() and desk.status() == "awaiting_approval"
    desk.decide("request_edits", notes="Make it shorter.")
    assert work() and desk.get("/draft").json()["edits_applied"] is False
    desk.decide("request_edits", 2, notes="Make it much shorter.")
    assert work() and desk.get("/draft").json()["edits_applied"] is True
    assert desk.findings("/draft") == [SHORT]
    assert desk.model.draft_tasks[-1]["edit_notes"] == "Make it much shorter."


def test_rejected_claim_in_an_edit_is_still_removed(owned_store):
    desk = paused(owned_store, [[SEATS], [SEATS, WRONG], []], actions=True, wrong=[WRONG])
    desk.decide("request_edits", notes="Say the team needs 15 seats.")
    assert desk.work() and desk.findings("/draft") == [SEATS]


def test_waiting_uses_no_working_time_and_a_slow_edit_returns_the_draft(owned_store):
    desk = paused(owned_store, [[PRICE], [SHORT], [PRICE]])
    # The first deadline passes while the owner is deciding.
    desk.sql("UPDATE research_runs SET deadline = now() - interval '3 days'")
    desk.decide("request_edits", notes="Make it shorter.")
    assert desk.work() and desk.findings("/draft") == [SHORT]
    desk.decide("request_edits", 2, notes="Longer again.")
    claim = ExecutionJournal(desk.store).claim_next()
    assert claim is not None and claim.deadline - timedelta(seconds=181) < desk.sql("SELECT now()").scalar_one()
    desk.sql("UPDATE research_runs SET deadline = now() - interval '1 second', lease_until = now() - interval '1 second'")
    assert desk.work() is False
    draft = desk.get("/draft").json()
    assert (draft["draft_version"], draft["edits_applied"]) == (3, False) and desk.findings("/draft") == [SHORT]
    # No working time is left, so only a final decision is possible.
    assert error(desk.decide("request_edits", 3, notes="Again.")) == (409, "edit_limit")
    assert desk.decide("approve", 3).json()["status"] == "completed"


def test_edit_rounds_are_limited(owned_store):
    desk = paused(owned_store, [[PRICE], [SHORT], [PRICE], [SHORT]])
    for version in (1, 2, 3):
        assert desk.decide("request_edits", version, notes="Change it.").status_code == 200
        assert desk.work() and desk.status() == "awaiting_approval"
    assert error(desk.decide("request_edits", 4, notes="Again.")) == (409, "edit_limit")


def test_send_requests_follow_the_recipient_rule(owned_store):
    desk = Desk(owned_store, [[PRICE]])
    assert error(desk.submit(deliver_to="other@example.com")) == (422, "recipient_not_allowed")
    assert error(desk.submit(deliver_to="not an address")) == (422, "invalid_request")
    desk.app.state.recipient_allowed = None
    assert error(desk.submit(deliver_to=READER)) == (422, "delivery_unavailable")
    desk.app.state.recipient_allowed = desk.allowed
    # Sending always needs approval, even when the caller turns review off.
    assert desk.submit(deliver_to=READER, require_approval=False).status_code == 202
    assert error(desk.submit(require_approval=True)) == (409, "submission_key_conflict")
    assert desk.submit(deliver_to=READER).status_code == 202
    assert desk.work() and desk.status() == "awaiting_approval"


def test_production_services_cannot_send(owned_store):
    from agent_research.deployment.api import create_service

    service = create_service(settings=Settings(_env_file=None,  # type: ignore[unexpected-keyword]
                                               database_url="postgresql://local/test"))
    assert service.state.recipient_allowed is None


@contextmanager
def approved(owned_store):
    desk = paused(owned_store, fields={"deliver_to": READER})
    assert desk.decide("approve").status_code == 200
    yield desk


@pytest.mark.parametrize("options,status,sent", [
    ({"fails": "timeout", "delivers": True}, "sent", 1),
    ({"fails": "timeout", "delivers": False}, "held", 0),
    ({"fails": "timeout", "delivers": True, "lookup_fails": True}, "held", 1),
    ({"fails": "refused", "delivers": False}, "failed", 0),
])
def test_uncertain_sends_are_settled_without_a_resend(owned_store, options, status, sent):
    with approved(owned_store) as desk:
        sender = outbox(**options)
        assert desk.deliver(sender) is True and desk.deliver(sender) is False
        assert desk.get().json()["delivery"] == {"status": status}
        assert sender.attempts == 1 and len(sender.sent) == sent


@pytest.mark.parametrize("delivers,status", [(True, "sent"), (False, "held")])
def test_worker_crash_during_a_send_is_not_followed_by_another_send(owned_store, delivers, status):
    with approved(owned_store) as desk:
        sender = outbox(fails="crash", delivers=delivers)
        with pytest.raises(KeyboardInterrupt):
            desk.deliver(sender)
        assert desk.deliver(sender) is False
        desk.sql("UPDATE report_deliveries SET lease_until = now() - interval '1 second'")
        assert desk.deliver(sender) is True
        assert desk.get().json()["delivery"] == {"status": status} and sender.attempts == 1


def test_delivery_stops_when_canceled_or_no_longer_allowed(owned_store):
    with approved(owned_store) as desk:
        sender = outbox()
        assert desk.cancel().status_code == 202
        assert desk.deliver(sender) is False
        assert desk.get().json()["delivery"] == {"status": "canceled"} and desk.status() == "completed"
        desk.model.drafts.append([PRICE])
        assert desk.submit(key="second", deliver_to=READER).status_code == 202 and desk.work()
        desk.decide("approve")
        desk.allowed = lambda _owner, _recipient: False
        assert desk.deliver(sender) is True
        assert desk.get().json()["delivery"] == {"status": "held"} and sender.attempts == 0


def test_logs_keep_notes_and_recipients_out(owned_store, caplog):
    with caplog.at_level("INFO"):
        desk = paused(owned_store, [[PRICE], [SHORT]], fields={"deliver_to": READER})
        desk.decide("request_edits", notes="Private edit note.")
        desk.work()
        desk.decide("approve", 2)
        desk.deliver(outbox())
    assert "report_decision" in caplog.text and "report_delivery" in caplog.text
    assert "Private edit note" not in caplog.text and READER not in caplog.text
