"""Trace a fixed rail job across a local worker restart."""

import argparse
import json
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.config import Settings
from agent_research.db.session import create_session_factory
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from agent_research.observability.langfuse import LangfuseSink
from agent_research.observability.metrics import read_research_metrics
from agent_research.observability.runtime import Observer
from agent_research.research.services.store import ResearchStore
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.run_recovery_offline import local_url
from scripts.run_research_offline import ROOT, fixed_rail_providers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["rail-restart"], required=True)
    parser.parse_args()
    url = local_url()
    schema = f"phase7_demo_{uuid4().hex}"
    admin = create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(CreateSchema(schema))
    engine = create_engine(url.update_query_dict({"options": f"-csearch_path={schema}"}), hide_parameters=True)
    try:
        owner = uuid4()
        config = Config(str(ROOT / "alembic.ini"))
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner})
        store = ResearchStore(create_session_factory(engine))
        generations = []
        sink = LangfuseSink(generations.append)
        first, resumed = Observer.offline(model_sink=sink), Observer.offline(model_sink=sink)
        app = create_app(settings=Settings(_env_file=None), research_store=store, authenticate=lambda _: owner,
                         submission_limit=LocalSubmissionLimit(), observer=first)
        with TestClient(app) as client:
            response = client.post("/api/v1/research", json={"query": "What does the rail notice confirm?"},
                                   headers={"Authorization": "Bearer offline-fixture", "Idempotency-Key": "rail-trace"})
            response.raise_for_status()
        job = UUID(response.json()["job_id"])
        model, search, extractor, _ = fixed_rail_providers()
        PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=first,
                               interrupt_before=["extract"]).run_once()
        with engine.begin() as connection:
            connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
        PostgresResearchWorker(store, model=model, search=search, extractor=extractor, observer=resumed).run_once()
        spans = first.spans() + resumed.spans()
        workers = [span for span in spans if span.name == "research.worker"]
        traces = {f"{span.context.trace_id:032x}" for span in workers}
        metrics = read_research_metrics(store.sessions)
        reports = store.list_reports(owner, job)
        if (len(traces) != 1 or len(workers) != 2 or len(reports) != 1 or not reports[0].data.sources
                or metrics.search_attempts != 1):
            raise RuntimeError("The demo did not preserve the trace and saved work")
        print(json.dumps({
            "trace_id": traces.pop(), "worker_claims": len(workers), "reports": len(reports),
            "searches": metrics.search_attempts, "model_records": len(generations),
            "known_cost_usd": metrics.known_cost_usd,
        }, indent=2))
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()


if __name__ == "__main__":
    main()
