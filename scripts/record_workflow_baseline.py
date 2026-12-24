"""Compare the fixed rail cases with their saved baseline, or record a new one."""

import argparse
import json
import logging
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import URL
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.agent import graph
from agent_research.config import Settings
from agent_research.db.models.recovery import RunAttemptRow, RunRow
from agent_research.db.session import create_session_factory
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from agent_research.research.services import ResearchStore
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.run_recovery_offline import local_url
from scripts.run_research_offline import ROOT, fixed_rail_providers

BASELINE = ROOT / "tests" / "fixtures" / "research" / "workflow-baseline-v1.json"
CASES = ("rail-notice", "rail-follow-up", "rail-conflict")
HEADERS = {"Authorization": "Bearer offline-fixture"}
UUID_TEXT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
TIME_TEXT = re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:\d\d)")


class CountedModel:
    def __init__(self, client):
        self.client = client
        self.calls: list[str] = []

    def generate_structured(self, task, schema):
        self.calls.append(schema.__name__)
        return self.client.generate_structured(task, schema)


@contextmanager
def graph_steps() -> Iterator[list[str]]:
    """Collect step names from the graph's own log, so tracing can stay off."""
    steps: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if isinstance(record.args, tuple) and str(record.msg).startswith("research_step "):
                steps.append(str(record.args[1]))

    handler, level = Collect(), graph.logger.level
    graph.logger.addHandler(handler)
    graph.logger.setLevel(logging.INFO)
    try:
        yield steps
    finally:
        graph.logger.removeHandler(handler)
        graph.logger.setLevel(level)


def local_app(store: ResearchStore, owner: UUID) -> FastAPI:
    return create_app(settings=Settings(_env_file=None), research_store=store,  # type: ignore[unexpected-keyword]
                      authenticate=lambda _: owner, submission_limit=LocalSubmissionLimit())


def public_routes() -> dict[str, list[str]]:
    app = create_app(settings=Settings(_env_file=None), readiness_probe=lambda: True)  # type: ignore[unexpected-keyword]
    return {path: sorted(methods) for path, methods in sorted(app.openapi()["paths"].items())}


def run_case(store: ResearchStore, owner: UUID, case: str) -> tuple[UUID, list[str], list[str]]:
    """Submit one case through the API and let one queued worker finish it."""
    with TestClient(local_app(store, owner)) as api:
        reply = api.post("/api/v1/research", json={"query": "What does the rail notice confirm?"},
                         headers={**HEADERS, "Idempotency-Key": f"baseline-{case}"})
        reply.raise_for_status()
    client, search, extractor, quality = fixed_rail_providers(case)
    model = CountedModel(client)
    worker = PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                    quality_review=model if quality is not None else None)
    with graph_steps() as steps:
        if not worker.run_once() or worker.run_once():
            raise RuntimeError("The worker must finish exactly one queued job")
    return UUID(reply.json()["job_id"]), steps, model.calls


def stable(data: Any) -> Any:
    """Replace random IDs and times. IDs are labeled in the order they first appear."""
    labels: dict[str, str] = {}
    value = UUID_TEXT.sub(lambda match: labels.setdefault(match[0], f"id-{len(labels) + 1}"), json.dumps(data))
    return json.loads(TIME_TEXT.sub("<time>", value))


def capture_case(store: ResearchStore, owner: UUID, case: str) -> dict[str, Any]:
    job, steps, model_calls = run_case(store, owner, case)
    with TestClient(local_app(store, owner)) as api:
        status = api.get(f"/api/v1/research/{job}", headers=HEADERS)
        report = api.get(f"/api/v1/research/{job}/report", headers=HEADERS)
    status.raise_for_status()
    report.raise_for_status()
    with store.sessions() as session:
        run = session.scalars(select(RunRow).where(RunRow.job_id == job)).one()
        claims = run.generation
        held, spent = session.execute(select(func.sum(RunAttemptRow.reserved), func.sum(RunAttemptRow.actual))
                                      .where(RunAttemptRow.run_id == run.id)).one()
    execution = store.get_job(owner, job).execution
    if execution is None:
        raise RuntimeError("The finished job has no run data")
    replies = stable({"status": status.json(), "report": report.json()})
    # The database returns these two lists in no fixed order.
    for name in ("sources", "citations"):
        replies["report"][name].sort(key=lambda item: json.dumps(item, sort_keys=True))
    return {
        **replies, "steps": steps, "model_calls": model_calls,
        "searches": execution.search_count, "pages": execution.extraction_count,
        "retries": execution.retry_count, "fallbacks": execution.fallback_count,
        "spend_usd": str(Decimal(spent)), "held_usd": str(Decimal(held)),
        "worker_claims": claims, "saved_reports": len(store.list_reports(owner, job)),
    }


def differences(saved: Any, current: Any, path: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(current, dict):
        return [found for key in sorted(saved.keys() | current.keys())
                for found in ([f"{path}.{key}".lstrip(".")] if (key in saved) != (key in current)
                              else differences(saved[key], current[key], f"{path}.{key}".lstrip(".")))]
    return [] if saved == current else [path]


@contextmanager
def temporary_store(url: URL) -> Iterator[tuple[ResearchStore, UUID]]:
    schema = f"baseline_{uuid4().hex}"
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
        yield ResearchStore(create_session_factory(engine)), owner
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, metavar="PATH", help="Save to a new file instead of comparing")
    args = parser.parse_args()
    if args.record is not None and args.record.exists():
        parser.error("That baseline already exists. Record a new version instead.")

    current: dict[str, Any] = {"version": 1, "routes": public_routes(), "cases": {}}
    with temporary_store(local_url()) as (store, owner):
        for case in CASES:
            started = perf_counter()
            result = current["cases"][case] = capture_case(store, owner, case)
            print(f"{case}: {result['status']['status']}, {len(result['steps'])} steps, "
                  f"{len(result['model_calls'])} model calls, {result['searches']} searches, "
                  f"{result['pages']} pages, ${result['spend_usd']}, {(perf_counter() - started) * 1000:.0f} ms")

    if args.record is not None:
        with args.record.open("x", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(current, indent=2) + "\n")
        print(f"Saved {args.record}")
        return 0
    changed = differences(json.loads(BASELINE.read_text(encoding="utf-8")), current)
    for path in changed:
        print(f"Changed: {path}", file=sys.stderr)
    if not changed:
        print("Matches the saved baseline.")
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
