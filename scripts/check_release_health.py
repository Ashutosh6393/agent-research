"""Print safe local release health without calling research providers."""

import argparse
import json
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from agent_research.config import Settings
from agent_research.db.session import create_database_engine, schema_is_ready
from agent_research.deployment.health import HEARTBEAT, queue_health, worker_health


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat", type=Path, default=HEARTBEAT)
    args = parser.parse_args()
    result: dict[str, object] = {"database": "unavailable", "worker": worker_health(args.heartbeat), "queue": None}
    try:
        engine = create_database_engine(Settings(_env_file=None))  # type: ignore[unexpected-keyword]
        try:
            if schema_is_ready(engine):
                result["database"] = "ready"
                result["queue"] = queue_health(engine)
        finally:
            engine.dispose()
    except (ValueError, SQLAlchemyError):
        pass
    print(json.dumps(result, sort_keys=True))
    return int(result["database"] != "ready" or result["worker"] != "ok" or result["queue"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
