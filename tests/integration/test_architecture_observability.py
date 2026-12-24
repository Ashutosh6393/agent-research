import json

import pytest

from agent_research.observability.metrics import read_research_metrics
from agent_research.observability.runtime import OFF, Observer
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption
from agent_research.workers.postgres import PostgresResearchWorker
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]
from test_question_routing import CLEAR, EXPLAIN, headers, question_api  # type: ignore[missing-import]
from test_report_approval import PRICE, READER, SHORT, Desk, outbox  # type: ignore[missing-import]
from test_report_review import SEATS, WRONG, ReviewedModel  # type: ignore[missing-import]
from test_research_actions import ASSESS, DOCUMENT  # type: ignore[missing-import]

NOTES = "Private edit note."


class TracedDesk(Desk):
    def __init__(self, owned_store, drafts, observer, **options):
        super().__init__(owned_store, drafts, **options)
        self.observer = self.app.state.observer = observer

    def work(self):
        return PostgresResearchWorker(self.store, search=self.search, extractor=self.pages, model=self.model,
                                      quality_review=self.model, documents=self.documents, observer=self.observer,
                                      research_actions=self.actions).run_once()

    def deliver(self, sender, **options):
        return super().deliver(sender, observer=self.observer, **options)

    def named(self, name):
        return [span for span in self.observer.spans() if span.name == name]


def edit_approve_and_send(desk, *, key="job"):
    assert desk.submit(key=key, deliver_to=READER).status_code == 202
    assert desk.work()
    assert desk.decide("request_edits", notes=NOTES).status_code == 200
    assert desk.work()
    assert desk.decide("approve", 2).status_code == 200
    sender = outbox()
    assert desk.deliver(sender) and len(sender.sent) == 1
    return desk.findings("/report")


def test_one_trace_follows_a_job_through_a_crash_a_decision_and_a_send(owned_store, monkeypatch):
    pause, crashes = ExecutionJournal.pause, [1]

    def crash_after_saving(self, *args, **kwargs):
        saved = pause(self, *args, **kwargs)
        if crashes:
            crashes.pop()
            raise RecoverableInterruption()
        return saved

    monkeypatch.setattr(ExecutionJournal, "pause", crash_after_saving)
    desk = TracedDesk(owned_store, [[PRICE]], Observer.offline())
    desk.submit(deliver_to=READER)
    assert desk.work() and desk.work() is False
    for _ in range(2):
        assert desk.decide("approve").status_code == 200
    assert desk.deliver(outbox()) and desk.deliver(outbox()) is False

    submitted, = desk.named("research.submit")
    found = [desk.named(f"research.{name}") for name in ("pause", "decision", "delivery")]
    assert [len(rows) for rows in found] == [1, 1, 1]
    for (span,) in found:
        assert span.context.trace_id == submitted.context.trace_id
        assert span.attributes["job_id"] == desk.job
    (paused,), (decided,), (sent,) = found
    assert paused.attributes["draft_version"] == decided.attributes["draft_version"] == 1
    assert decided.attributes["decision"] == "approve" and decided.attributes["waited_seconds"] >= 0
    assert sent.attributes["outcome"] == "sent"
    assert {span.attributes.get("job_id") for span in desk.named("api.request")} == {None, desk.job}


@pytest.mark.parametrize("ending,decision", [("cancel", "cancel"), ("expire", "expire")])
def test_cancel_and_expiry_are_recorded_as_decisions(owned_store, ending, decision):
    desk = TracedDesk(owned_store, [[PRICE]], Observer.offline())
    desk.submit(require_approval=True)
    desk.work()
    if ending == "cancel":
        desk.cancel()
    else:
        desk.sql("UPDATE report_reviews SET expires_at = now() - interval '1 second'")
        assert desk.work() is False
    span, = desk.named("research.decision")
    assert span.attributes["decision"] == decision and span.attributes["job_id"] == desk.job


def test_trace_and_logs_hold_no_private_text(owned_store, caplog):
    desk = TracedDesk(owned_store, [[PRICE], [SHORT]], Observer.offline())
    with caplog.at_level("INFO"):
        edit_approve_and_send(desk)
    recorded = json.dumps([[span.name, dict(span.attributes)] for span in desk.observer.spans()]) + caplog.text
    assert len(desk.named("research.decision")) == 2
    for private in (NOTES, READER, PRICE, SHORT, "Compare the monthly total", "local-"):
        assert private not in recorded


def test_results_are_the_same_with_tracing_on_and_off(owned_store):
    results = []
    for name, observer in (("off", OFF), ("on", Observer.offline())):
        desk = TracedDesk(owned_store, [[PRICE], [SHORT]], observer)
        findings = edit_approve_and_send(desk, key=name)
        execution = desk.store.get_job(desk.owner, desk.job).execution
        results.append((findings, desk.model.schemas, execution.model_dump(
            exclude={"execution_id", "started_at", "completed_at"})))
    assert results[0] == results[1]


class BrokenSpan:
    def set_attributes(self, _values):
        raise ConnectionError("private collector error")

    set_status = set_attributes


@pytest.mark.parametrize("stage", ["start", "attributes", "end"])
def test_broken_tracing_changes_nothing(owned_store, caplog, stage):
    class BrokenManager:
        def __enter__(self):
            return BrokenSpan() if stage != "end" else None

        def __exit__(self, *_error):
            if stage == "end":
                raise ConnectionError("private collector error")
            return False

    class BrokenTracer:
        def start_as_current_span(self, *_args, **_options):
            if stage == "start":
                raise ConnectionError("private collector error")
            return BrokenManager()

    desk = TracedDesk(owned_store, [[PRICE], [SHORT]], Observer(BrokenTracer()))
    assert edit_approve_and_send(desk) == [SHORT]
    assert desk.get().json()["delivery"] == {"status": "sent"}
    assert "trace_record_failed" in caplog.text and "private collector error" not in caplog.text


def test_saved_rows_give_the_counts(owned_store):
    desk = TracedDesk(owned_store, [[WRONG], [SEATS], ["The field team needs 12."]], OFF, actions=True)
    desk.model.wrong = {WRONG}
    # The edit has to fit in the budget left by one revision.
    desk.submit(deliver_to=READER)
    desk.work()
    waiting = read_research_metrics(desk.store.sessions)
    assert (waiting.waiting_for_approval, waiting.decisions_approved) == (1, 0)
    desk.sql("UPDATE report_reviews SET created_at = created_at - interval '1 hour'")
    desk.decide("request_edits", notes=NOTES)
    desk.work()
    desk.decide("approve", 2)
    desk.decide("approve", 2)
    ready = read_research_metrics(desk.store.sessions)
    assert (ready.deliveries_pending, ready.deliveries_sent) == (1, 0)
    desk.deliver(outbox())
    data = read_research_metrics(desk.store.sessions)
    assert (data.decisions_approved, data.decisions_edits, data.decisions_rejected) == (1, 1, 0)
    assert (data.waiting_for_approval, data.deliveries_pending, data.deliveries_sent) == (0, 0, 1)
    assert data.average_wait_seconds is not None and 1800 <= data.average_wait_seconds < 1900
    assert (data.completed, data.research_actions, data.report_revisions) == (1, 2, 1)


def test_restarted_worker_counts_each_action_once(owned_store, monkeypatch):
    from agent_research.reliability.effects import ReplayStore

    save, seen = ReplayStore.record_usage, []

    def interrupted(self, *args):
        save(self, *args)
        seen.append(1)
        if len(seen) == 3:
            raise RecoverableInterruption()

    monkeypatch.setattr(ReplayStore, "record_usage", interrupted)
    desk = TracedDesk(owned_store, [], OFF, actions=True)
    desk.model = ReviewedModel([DOCUMENT, ASSESS], [[SEATS]])
    desk.submit()
    assert desk.work() and desk.status() == "running"
    desk.expire_claim()
    assert desk.work() and desk.status() == "completed"
    assert read_research_metrics(desk.store.sessions).research_actions == 2


def counters(observer):
    data = observer.metric_reader.get_metrics_data()
    return {(metric.name, point.attributes.get("route")): point.value
            for resource in data.resource_metrics for scope in resource.scope_metrics for metric in scope.metrics
            if metric.name.startswith("agent_research.question") for point in metric.data.data_points}


def test_question_routes_and_direct_costs_are_counted(owned_store):
    _, store, owner, _ = owned_store
    api, _ = question_api(store, owner)
    observer = api.app.state.observer = Observer.offline()
    with api:
        api.post("/api/v1/questions", json={"query": EXPLAIN}, headers=headers("direct"))
        for _ in range(2):
            api.post("/api/v1/questions", json={"query": "What is the latest rail timetable?"}, headers=headers("job"))
    assert counters(observer) == {
        ("agent_research.questions", "direct"): 1, ("agent_research.questions", "research"): 1,
        ("agent_research.question_cost_usd", "direct"): pytest.approx(0.01)}
    spans = [span for span in observer.spans() if span.name == "question.route"]
    assert [span.attributes["route_choice"] for span in spans] == ["direct", "research"]
    assert CLEAR["answer"] not in repr([span.attributes for span in observer.spans()])


def test_cost_that_moves_to_a_job_is_not_counted_twice(owned_store):
    _, store, owner, _ = owned_store
    api, _ = question_api(store, owner, CLEAR | {"unclear": True})
    observer = api.app.state.observer = Observer.offline()
    with api:
        assert api.post("/api/v1/questions", json={"query": EXPLAIN}, headers=headers()).status_code == 202
    assert counters(observer) == {("agent_research.questions", "research"): 1}
    assert read_research_metrics(store.sessions).known_cost_usd == "0.01"
