"""Upgrade with old jobs in place, turn new work off, and prepare a return to the older release."""

import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from agent_research.db.session import schema_is_ready
from agent_research.reliability.effects import ReplayStore
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption
from agent_research.research.schemas import ResearchRequest
from agent_research.workers.postgres import PostgresResearchWorker
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]
from test_question_routing import CLEAR, EXPLAIN, headers, question_api  # type: ignore[missing-import]
from test_report_approval import PRICE, READER, SHORT, Desk, error, outbox, paused  # type: ignore[missing-import]
from test_report_review import SEATS, ReviewedModel  # type: ignore[missing-import]
from test_research_actions import ASSESS, DOCUMENT  # type: ignore[missing-import]

OLD, NEW = "0009_research_run_stage", "0010_report_approval"


def alembic(engine, action, revision):
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        getattr(command, action)(config, revision)


def blockers(engine):
    from agent_research.deployment.rollback import rollback_status

    result = rollback_status(engine)
    found = {name: count for name, count in result["blockers"].items() if count}
    assert result["ready"] is (not found)
    return found


def test_old_jobs_finish_after_the_upgrade(owned_store):
    engine, store, owner, _ = owned_store
    journal = ExecutionJournal(store)

    def worker(providers, **options):
        model, search, extractor = providers
        return PostgresResearchWorker(store, model=model, search=search, extractor=extractor, **options)

    finished = journal.submit(owner, "finished", ResearchRequest(query="rail"))
    assert worker(local_providers()).run_once()
    halfway, providers = journal.submit(owner, "halfway", ResearchRequest(query="rail")), local_providers()
    assert worker(providers, interrupt_before=["extract"]).run_once()
    queued = journal.submit(owner, "queued", ResearchRequest(query="rail"))
    before = store.list_reports(owner, finished)

    # These rows now have the older shape, with no approval columns or tables.
    alembic(engine, "downgrade", OLD)
    assert "waiting" not in {row["name"] for row in inspect(engine).get_columns("research_runs")}
    assert not schema_is_ready(engine)
    alembic(engine, "upgrade", "head")
    assert schema_is_ready(engine)

    assert worker(local_providers()).run_once()
    assert store.get_job(owner, queued).status == "completed"
    desk = Desk(owned_store, [])
    desk.job = halfway
    desk.expire_claim()
    assert worker(providers).run_once() and not worker(providers).run_once()
    assert store.get_job(owner, halfway).status == "completed"
    # The saved plan and search were reused.
    assert (providers[0].calls, providers[1].calls) == (2, 1)
    assert store.list_reports(owner, finished) == before
    for job in (finished, halfway, queued):
        desk.job = job
        assert desk.get("/report").status_code == 200 and len(desk.get("/report").json()["citations"]) == 1


def test_turned_off_features_let_started_work_finish(owned_store):
    desk = Desk(owned_store, [[PRICE], [SEATS]])
    desk.submit(key="paused", deliver_to=READER)
    assert desk.work()
    waiting = desk.job

    desk.actions, desk.model = True, ReviewedModel([DOCUMENT, ASSESS], [[SEATS]])
    desk.submit(key="started")
    with pytest.MonkeyPatch.context() as patch:
        save, seen = ReplayStore.record_usage, []

        def interrupted(self, *args):
            save(self, *args)
            seen.append(1)
            if len(seen) == 3:
                raise RecoverableInterruption()

        patch.setattr(ReplayStore, "record_usage", interrupted)
        assert desk.work()
    started = desk.job

    # Turn everything new off, as an operator would.
    desk.actions = False
    desk.app.state.approval_requests_enabled = False
    assert error(desk.submit(key="more", require_approval=True)) == (422, "approval_unavailable")
    assert error(desk.submit(key="more", deliver_to=READER)) == (422, "approval_unavailable")
    assert desk.submit(key="paused", deliver_to=READER).json()["job_id"] == waiting

    desk.job = started
    desk.expire_claim()
    assert desk.work() and desk.status() == "completed"
    assert desk.store.get_job(desk.owner, started).execution.action_count == 2
    assert desk.model.schemas.count("ResearchPlan") == 1

    desk.job = waiting
    assert desk.get("/draft").status_code == 200
    assert desk.decide("approve").status_code == 200
    assert desk.get().json()["delivery"] == {"status": "pending"}
    sender = outbox()
    assert desk.deliver(sender) and not desk.deliver(sender)
    assert len(sender.sent) == 1

    desk.model = ReviewedModel([], [[PRICE]], questions=("price",))
    desk.submit(key="new")
    assert desk.work() and desk.status() == "completed"
    assert "ActionProposal" not in desk.model.schemas


def test_approval_switch_is_a_setting():
    from agent_research.config import Settings
    from agent_research.main import create_app

    def switch(**changes):
        settings = Settings(_env_file=None, **changes)  # type: ignore[unexpected-keyword]
        return create_app(settings=settings, readiness_probe=lambda: True).state.approval_requests_enabled

    assert switch() is True and switch(approval_requests_enabled=False) is False


def test_edited_draft_survives_a_worker_restart(owned_store):
    desk = paused(owned_store, [[PRICE], [SHORT]])
    desk.decide("request_edits", notes="Make it shorter.")
    # Each call builds a new worker, so nothing is kept in memory.
    assert desk.work() and desk.status() == "awaiting_approval"
    assert desk.work() is False
    assert desk.decide("approve", 2).status_code == 200 and desk.findings("/report") == [SHORT]


def test_rollback_waits_for_approval_jobs(owned_store):
    engine = owned_store[0]
    desk = Desk(owned_store, [[PRICE], [SHORT]])
    assert blockers(engine) == {}
    desk.submit(require_approval=True)
    assert blockers(engine) == {"approval_jobs_unfinished": 1}
    desk.work()
    assert blockers(engine) == {"waiting_for_approval": 1}
    desk.decide("request_edits", notes="Make it shorter.")
    assert blockers(engine) == {"approval_jobs_unfinished": 1}
    desk.work()
    desk.decide("approve", 2)
    assert blockers(engine) == {}


def test_rollback_waits_for_started_and_already_charged_jobs(owned_store):
    engine, store, owner, _ = owned_store
    api, _ = question_api(store, owner, CLEAR | {"unclear": True})
    with api:
        assert api.post("/api/v1/questions", json={"query": EXPLAIN}, headers=headers("charged")).status_code == 202
        assert blockers(engine) == {"queued_jobs_with_earlier_cost": 1}
        charged = store.list_jobs(owner, offset=0, limit=1, status="queued", created_from=None, created_before=None)
        api.post(f"/api/v1/research/{charged[0].id}/cancel", headers=headers())
        # The older worker stops on a job canceled before it started. This one closes it.
        assert blockers(engine) == {"canceled_before_start": 1}
        model, search, extractor = local_providers()
        assert not PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
        # A plain queued job is safe for either release.
        api.post("/api/v1/research", json={"query": "rail"}, headers=headers("plain"))
    assert blockers(engine) == {}
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                  interrupt_before=["extract"]).run_once()
    assert blockers(engine) == {"jobs_in_progress": 1}


def test_changing_the_marker_keeps_every_record(owned_store):
    engine = owned_store[0]
    desk = paused(owned_store, [[PRICE]], fields={"deliver_to": READER})
    desk.decide("approve")
    counts = {name: desk.count(name) for name in ("report_reviews", "report_deliveries", "research_reports")}
    alembic(engine, "stamp", OLD)
    # This release now refuses to work, and the older one accepts the database.
    assert not schema_is_ready(engine)
    assert {name: desk.count(name) for name in counts} == counts
    # Older code writes only the columns it knows.
    desk.sql("INSERT INTO research_jobs (id, user_id, status, request, request_version) "
             "SELECT gen_random_uuid(), user_id, 'queued', request, request_version FROM research_jobs "
             "WHERE request IS NOT NULL LIMIT 1")
    desk.sql("INSERT INTO research_runs (id, job_id, owner_id, submission_key, generation, cancel_requested, terminal) "
             "SELECT gen_random_uuid(), id, user_id, 'older', 0, false, false FROM research_jobs "
             "WHERE id NOT IN (SELECT job_id FROM research_runs) AND request IS NOT NULL ORDER BY created_at DESC LIMIT 1")
    alembic(engine, "stamp", NEW)
    assert schema_is_ready(engine) and desk.findings("/report") == [PRICE]
    assert desk.sql("SELECT approval_required OR waiting FROM research_runs "
                    "WHERE submission_key = 'older'").scalar_one() is False
    sender = outbox()
    assert desk.deliver(sender) and not desk.deliver(sender) and len(sender.sent) == 1


def test_rollback_command_prints_counts_only(owned_store, monkeypatch, capsys):
    from agent_research.deployment import rollback

    engine = owned_store[0]
    desk = paused(owned_store, [[PRICE]], fields={"deliver_to": READER})
    monkeypatch.setattr(rollback, "create_database_engine", lambda _settings: engine)
    assert rollback.main() == 1
    first = capsys.readouterr().out
    assert json.loads(first)["blockers"]["waiting_for_approval"] == 1
    desk.decide("approve")
    assert rollback.main() == 0
    second = json.loads(capsys.readouterr().out)
    assert second["ready"] is True and second["deliveries_kept"] == {"pending": 1, "sending": 0, "held": 0}
    assert not any(private in first for private in (READER, PRICE, desk.job))
    alembic(engine, "stamp", OLD)
    assert rollback.main() == 1
    assert json.loads(capsys.readouterr().out) == {"ready": False, "error": "schema_not_ready"}


def test_waiting_job_is_not_a_stuck_queue(owned_store):
    from agent_research.deployment.health import queue_health

    desk = paused(owned_store)
    desk.sql("UPDATE research_jobs SET created_at = now() - interval '1 day'")
    health = queue_health(owned_store[0])
    assert (health["queued"], health["oldest_wait_seconds"]) == (0, 0)
