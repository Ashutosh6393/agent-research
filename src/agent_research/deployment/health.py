import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from time import time

from sqlalchemy import Engine, func, select

from agent_research.db.models.recovery import BreakerRow, RunAttemptRow, RunRow
from agent_research.db.models.research import JobRow

HEARTBEAT = Path("/tmp/agent-research-worker.json")


def write_heartbeat(path: Path = HEARTBEAT, *, now: Callable[[], float] = time) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"seen_at": now()}), encoding="utf-8")
    temporary.replace(path)


def worker_health(path: Path = HEARTBEAT, *, now: Callable[[], float] = time) -> str:
    try:
        stamp = json.loads(path.read_text(encoding="utf-8"))["seen_at"]
        age = now() - stamp
    except (OSError, ValueError, KeyError, TypeError):
        return "unknown"
    return "ok" if 0 <= age < 30 else "stale"


def queue_health(engine: Engine) -> dict:
    with engine.connect() as connection:
        now = connection.scalar(select(func.now())) or datetime.now(timezone.utc)
        count, oldest = connection.execute(
            select(func.count(RunRow.id), func.min(JobRow.created_at))
            .join(JobRow, RunRow.job_id == JobRow.id)
            .where(RunRow.terminal.is_(False), RunRow.cancel_requested.is_(False), RunRow.waiting.is_(False),
                   (RunRow.lease_until.is_(None) | (RunRow.lease_until <= now))),
        ).one()
        breakers = connection.execute(select(BreakerRow.provider, BreakerRow.resume_at, BreakerRow.failures))
        providers = {"openai": "unknown", "xai": "unknown", "tavily": "unknown"}
        for provider, resume_at, failures in breakers:
            if provider in providers:
                providers[provider] = ("open" if resume_at and resume_at > now
                                       else "degraded" if failures else "closed")
    return {"queued": count, "oldest_wait_seconds": max(0, (now - oldest).total_seconds()) if oldest else 0,
            "providers": providers}


def job_counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as connection:
        rows = connection.execute(select(JobRow.status, func.count()).group_by(JobRow.status))
        return {status: count for status, count in rows}


def model_spend(engine: Engine) -> dict:
    actual = RunAttemptRow.actual
    with engine.connect() as connection:
        cost, unknown = connection.execute(
            select(func.sum(actual), func.count() - func.count(actual)).select_from(RunAttemptRow),
        ).one()
    return {"known_cost_usd": format(cost.normalize(), "f") if cost is not None else "0",
            "unknown_cost_attempts": unknown}
