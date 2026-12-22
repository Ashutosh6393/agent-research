from sqlalchemy import text
from fastapi.testclient import TestClient
import pytest

from agent_research.config import Settings
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import]


def test_new_worker_keeps_submission_trace_after_restart(owned_store):
    pytest.importorskip("opentelemetry.sdk")
    from agent_research.observability.runtime import Observer
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    first_observer, fresh_observer = Observer.offline(), Observer.offline()
    app = create_app(settings=Settings(_env_file=None), research_store=store, authenticate=lambda _: owner,
                     submission_limit=LocalSubmissionLimit(), observer=first_observer)
    headers = {"Authorization": "Bearer private-fixture", "Idempotency-Key": "observability"}
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post("/api/v1/research", json={"query": "fixture-private-topic"}, headers=headers)
            assert response.status_code == 202
    model, search, extractor = local_providers()
    first = PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=first_observer,
                                   interrupt_before=["extract"])
    assert first.run_once()
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    fresh = PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=fresh_observer)
    assert fresh.run_once() and not fresh.run_once()
    job_id = response.json()["job_id"]
    spans = first_observer.spans() + fresh_observer.spans()
    submissions = [span for span in spans if span.name == "research.submit"]
    workers = [span for span in spans if span.name == "research.worker"]
    assert len(submissions) == len(workers) == 2
    assert {span.context.trace_id for span in workers} == {submissions[0].context.trace_id}
    assert {span.context.span_id for span in workers}.__len__() == 2
    assert all(span.parent.span_id == submissions[0].context.span_id for span in workers)
    assert search.calls == 1
    assert any(span.name == "research.verify" and span.attributes["job_id"] == job_id for span in spans)
    assert "fixture-private-topic" not in repr([span.attributes for span in spans])


def test_release_trace_spans_api_and_resumed_worker_without_secret_text(owned_store):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    from agent_research.observability.export import configured_observer
    from agent_research.workers.postgres import PostgresResearchWorker

    received = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()

    engine, store, owner, _ = owned_store
    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        settings = Settings.model_validate({"observability_mode": "otlp",
                                            "otlp_endpoint": f"http://127.0.0.1:{server.server_port}"})
        first, second = configured_observer(settings), configured_observer(settings)
        try:
            app = create_app(settings=settings, research_store=store, authenticate=lambda _: owner,
                             submission_limit=LocalSubmissionLimit())
            with TestClient(app) as client:
                accepted = client.post("/api/v1/research", json={"query": "private fixture prompt"},
                                       headers={"Authorization": "Bearer fixture-private-token",
                                                "Idempotency-Key": "release-trace"})
                assert accepted.status_code == 202
            model, search, extractor = local_providers()
            assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=first,
                                          interrupt_before=["extract"]).run_once()
            with engine.begin() as connection:
                connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
            assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                          observer=second).run_once()
        finally:
            first.close()
            second.close()
            server.shutdown()
            thread.join()
    traces = [ExportTraceServiceRequest.FromString(body) for path, body in received if path == "/v1/traces"]
    spans = [span for trace in traces for resource in trace.resource_spans for scope in resource.scope_spans
             for span in scope.spans]
    submitted = next(span for span in spans if span.name == "research.submit")
    workers = [span for span in spans if span.name == "research.worker"]
    assert len(workers) == 2
    assert all(span.trace_id == submitted.trace_id and span.parent_span_id == submitted.span_id for span in workers)
    assert search.calls == 1
    assert all(b"private fixture prompt" not in body and b"fixture-private-token" not in body for _, body in received)


def test_metrics_show_one_completion_with_no_job_labels(owned_store):
    from agent_research.observability.metrics import read_research_metrics
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchRequest
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, _ = owned_store
    job = ExecutionJournal(store).submit(owner, "metrics", ResearchRequest(query="rail"))
    model, search, extractor = local_providers()
    worker = PostgresResearchWorker(store, model=model, search=search, extractor=extractor)
    assert worker.run_once() and not worker.run_once()
    data = read_research_metrics(store.sessions)
    assert data.completed == 1
    assert data.model_attempts == 2
    assert data.known_cost_usd == "0.02"
    assert str(job) not in data.model_dump_json()


def test_provider_cost_metrics_keep_unknown_charges_separate(owned_store):
    from decimal import Decimal

    from agent_research.llm.router import ModelRoute, ModelRouter
    from agent_research.observability.metrics import read_research_metrics
    from agent_research.reliability.errors import FailureCode, ProviderFailure
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchRequest
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, _ = owned_store
    ExecutionJournal(store).submit(owner, "fallback-cost", ResearchRequest(query="rail"))
    model, search, extractor = local_providers()

    class Primary:
        def generate_structured(self, task, schema):
            if schema.__name__ == "ResearchPlan":
                raise ProviderFailure(FailureCode.QUOTA, operation="model", provider="openai")
            return model.generate_structured(task, schema)

    def estimate(_task, _tokens):
        return Decimal("0.03")

    router = ModelRouter(primary=ModelRoute("openai", Primary(), estimate), backup=ModelRoute("xai", model, estimate))
    assert PostgresResearchWorker(store, router=router, search=search, extractor=extractor).run_once()
    metrics = read_research_metrics(store.sessions)
    assert metrics.fallback_count == 1
    assert metrics.by_provider["openai"].known_cost_usd == "0.01"
    assert metrics.by_provider["openai"].unknown_cost_attempts == 1
    assert metrics.by_provider["xai"].known_cost_usd == "0.01"
    assert metrics.by_provider["xai"].unknown_cost_attempts == 0


def test_metrics_count_successful_tools_and_checked_evidence(owned_store):
    from agent_research.observability.metrics import read_research_metrics
    from agent_research.reliability.journal import ExecutionJournal
    from agent_research.research.schemas import ResearchRequest
    from agent_research.workers.postgres import PostgresResearchWorker

    _, store, owner, _ = owned_store
    ExecutionJournal(store).submit(owner, "quality-metrics", ResearchRequest(query="rail"))
    model, search, extractor = local_providers()
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor).run_once()
    data = read_research_metrics(store.sessions)
    assert (data.search_successes, data.extraction_successes) == (1, 1)
    assert (data.covered_questions, data.expected_questions) == (1, 1)
    assert (data.valid_citations, data.checked_citations) == (1, 1)


def test_replayed_attempt_does_not_double_count_usage(owned_store, monkeypatch):
    pytest.importorskip("opentelemetry.sdk")
    from agent_research.observability.metrics import read_research_metrics
    from agent_research.observability.runtime import Observer
    from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption
    from agent_research.research.schemas import ResearchRequest
    from agent_research.workers.postgres import PostgresResearchWorker

    engine, store, owner, _ = owned_store
    ExecutionJournal(store).submit(owner, "replay-metrics", ResearchRequest(query="rail"))
    model, search, extractor = local_providers()
    original = ExecutionJournal.complete_attempt
    records = []
    obs = Observer.offline(model_sink=records.append)

    def stop_after_save(journal, claim, key, result, *, actual):
        original(journal, claim, key, result, actual=actual)
        raise RecoverableInterruption()

    with monkeypatch.context() as local:
        local.setattr(ExecutionJournal, "complete_attempt", stop_after_save)
        assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=obs).run_once()
    with engine.begin() as connection:
        connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
    assert PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=obs).run_once()
    assert [event.template for event in records] == ["plan/v1", "synthesis/v1"]
    data = read_research_metrics(store.sessions)
    assert data.model_attempts == model.calls == 2
    assert data.known_cost_usd == "0.02"
