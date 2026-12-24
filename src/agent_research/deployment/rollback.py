"""Check whether an older release could take over this database. Reads counts only and changes nothing."""

import json

from sqlalchemy import Engine, exists, func, select
from sqlalchemy.exc import SQLAlchemyError

from agent_research.config import Settings
from agent_research.db.models.recovery import DeliveryRow, RunAttemptRow, RunRow
from agent_research.db.session import create_database_engine, schema_is_ready


def rollback_status(engine: Engine) -> dict:
    """List the jobs an older release would handle wrongly, and the deliveries it would leave alone."""
    unfinished = RunRow.terminal.is_(False) & RunRow.cancel_requested.is_(False)
    plain = RunRow.approval_required.is_(False)
    charged = exists().where(RunAttemptRow.run_id == RunRow.id)
    checks = {
        "waiting_for_approval": (RunRow.waiting.is_(True),),
        "approval_jobs_unfinished": (RunRow.waiting.is_(False), RunRow.approval_required.is_(True)),
        "jobs_in_progress": (plain, RunRow.generation > 0),
        "queued_jobs_with_earlier_cost": (plain, RunRow.generation == 0, charged),
    }
    # Older workers fail on these. This release closes them on its next claim.
    canceled = select(func.count()).select_from(RunRow).where(
        RunRow.terminal.is_(False), RunRow.cancel_requested.is_(True), RunRow.generation == 0)
    with engine.connect() as connection:
        blockers = {name: connection.scalar(select(func.count()).select_from(RunRow).where(unfinished, *rules)) or 0
                    for name, rules in checks.items()}
        blockers["canceled_before_start"] = connection.scalar(canceled) or 0
        deliveries = {status: count for status, count in connection.execute(
            select(DeliveryRow.status, func.count()).group_by(DeliveryRow.status))}
    return {"ready": not any(blockers.values()), "blockers": blockers,
            "deliveries_kept": {status: deliveries.get(status, 0) for status in ("pending", "sending", "held")}}


def main() -> int:
    try:
        engine = create_database_engine(Settings(_env_file=None))  # type: ignore[unexpected-keyword]
        try:
            result = rollback_status(engine) if schema_is_ready(engine) else {
                "ready": False, "error": "schema_not_ready"}
        finally:
            engine.dispose()
    except (ValueError, SQLAlchemyError):
        result = {"ready": False, "error": "database_unavailable"}
    print(json.dumps(result, sort_keys=True))
    return int(not result["ready"])


if __name__ == "__main__":
    raise SystemExit(main())
