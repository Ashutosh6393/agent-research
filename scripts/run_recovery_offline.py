"""Run the rail workflow across two independent local worker processes."""

import argparse
import os
import re
import subprocess
import sys
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.db.session import create_session_factory
from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from agent_research.research.services.store import ResearchStore
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.run_research_offline import ROOT, fixed_rail_providers


def local_url() -> URL:
    address = os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL")
    if not address:
        raise SystemExit("Set AGENT_RESEARCH_TEST_DATABASE_URL to the dedicated local database.")
    url = make_url(address)
    if url.host not in {"127.0.0.1", "localhost", "::1"} or url.database != "agent_research_test" or url.query:
        raise SystemExit("Use the dedicated agent_research_test database on localhost without URL options.")
    return url


STOP_POINTS = ("extract", "synthesize", "verify")


def worker(url: URL, schema: str, *, stop_before: str | None, count: int) -> None:
    if re.fullmatch(r"phase5_demo_[0-9a-f]{32}", schema) is None:
        raise SystemExit("Worker access is limited to a temporary demo schema.")
    engine = create_engine(url.update_query_dict({"options": f"-csearch_path={schema}"}), hide_parameters=True)
    try:
        model, search, extractor, quality = fixed_rail_providers("rail-follow-up")
        store = ResearchStore(create_session_factory(engine))
        if stop_before:
            runner = PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                            quality_review=quality, interrupt_before=[stop_before])
        else:
            class NoRepeatedSearch:
                def search(self, query):
                    raise AssertionError("The resumed worker attempted to repeat the saved search")

            runner = PostgresResearchWorker(store, model=model, search=NoRepeatedSearch(), extractor=extractor,
                                            quality_review=quality)
        for _ in range(count):
            if not runner.run_once():
                raise SystemExit("The worker did not claim the demo job.")
    finally:
        engine.dispose()


def demo(url: URL, *, stop_before: str = "extract", count: int = 1) -> int:
    if stop_before not in STOP_POINTS or not 1 <= count <= 50:
        raise ValueError("Choose a saved stop point and between 1 and 50 jobs")
    schema = f"phase5_demo_{uuid4().hex}"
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
        journal = ExecutionJournal(store)
        jobs = [journal.submit(owner, f"rail-restart-{index}", ResearchRequest(
            query="When did service stop?", max_iterations=1)) for index in range(count)]
        args = [sys.executable, "-m", "scripts.run_recovery_offline", "--worker-schema", schema, "--count", str(count)]
        subprocess.run([*args, "--stop-before", stop_before], cwd=ROOT, check=True, timeout=90)
        saved_ids = {}
        for job in jobs:
            before = store.get_job(owner, job)
            if before.status != "running" or before.execution is None or store.list_reports(owner, job):
                raise RuntimeError("The first worker did not leave the run paused")
            saved_ids[job] = before.execution.execution_id
        # The demo simulates the elapsed lease without making anyone wait.
        with engine.begin() as connection:
            connection.execute(text("UPDATE research_runs SET lease_until = now() - interval '1 second'"))
        subprocess.run(args, cwd=ROOT, check=True, timeout=90)
        for job in jobs:
            after = store.get_job(owner, job)
            reports = store.list_reports(owner, job)
            if (after.execution is None or after.execution.execution_id != saved_ids[job]
                    or after.execution.search_count != 1 or len(reports) != 1 or reports[0].version != 1
                    or not reports[0].data.sources or not reports[0].data.key_findings):
                raise RuntimeError("The resumed run did not save one cited report")
            if count == 1:
                print(reports[0].data.executive_summary)
                for source in store.list_sources(owner, job):
                    if source.source_id in reports[0].data.sources:
                        print(source.canonical_url)
        print(f"Recovered {count}/{count} jobs paused before {stop_before}. Each kept its saved search and one report.")
        return count
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["restart-after-search"], default="restart-after-search")
    parser.add_argument("--worker-schema", help=argparse.SUPPRESS)
    parser.add_argument("--stop-before", choices=STOP_POINTS)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.worker_schema:
        worker(local_url(), args.worker_schema, stop_before=args.stop_before, count=args.count)
    else:
        demo(local_url(), stop_before=args.stop_before or "extract", count=args.count)
