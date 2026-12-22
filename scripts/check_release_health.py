"""Print safe local release health without calling research providers."""

import argparse
import json
from pathlib import Path

from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from agent_research.config import Settings
from agent_research.db.session import create_database_engine, schema_is_ready
from agent_research.deployment.health import HEARTBEAT, model_spend, queue_health, worker_health
from agent_research.deployment.redis import create_redis_client


def health_report(settings: Settings, heartbeat: Path, *, max_queue_wait_seconds: float | None = None) -> dict:
    worker = worker_health(heartbeat)
    redis = "not_configured"
    if settings.redis_url is not None:
        try:
            with create_redis_client(settings.redis_url, settings.database_timeout_seconds) as cache:
                redis = "ready" if cache.ping() else "unavailable"
        except (RedisError, ValueError, OSError):
            redis = "unavailable"

    database, queue, spend = "unavailable", None, None
    try:
        engine = create_database_engine(settings)
        try:
            if schema_is_ready(engine):
                queue = queue_health(engine)
                spend = model_spend(engine)
                database = "ready"
        finally:
            engine.dispose()
    except (ValueError, SQLAlchemyError):
        pass
    alerts = []
    if database != "ready":
        alerts.append("database_unavailable")
    if redis == "unavailable" or (redis == "not_configured" and settings.environment == "production"):
        alerts.append("redis_unavailable")
    if worker != "ok":
        alerts.append(f"worker_{worker}")
    if queue and max_queue_wait_seconds is not None and queue["oldest_wait_seconds"] > max_queue_wait_seconds:
        alerts.append("queue_wait_exceeded")
    return {"database": database, "redis": redis, "worker": worker, "queue": queue,
            "spend": spend, "alerts": alerts}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat", type=Path, default=HEARTBEAT)
    parser.add_argument("--max-queue-wait-seconds", type=int)
    args = parser.parse_args()
    if args.max_queue_wait_seconds is not None and args.max_queue_wait_seconds < 0:
        parser.error("--max-queue-wait-seconds must be nonnegative")
    settings = Settings(_env_file=None)  # type: ignore[unexpected-keyword]
    result = health_report(settings, args.heartbeat, max_queue_wait_seconds=args.max_queue_wait_seconds)
    print(json.dumps(result, sort_keys=True))
    return int(bool(result["alerts"]))


if __name__ == "__main__":
    raise SystemExit(main())
