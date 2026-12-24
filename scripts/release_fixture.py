"""Fixed local providers and caller for the container rehearsal."""

import argparse
from uuid import UUID

import httpx
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from agent_research.config import Settings
from agent_research.db.session import create_database_engine, create_session_factory, schema_is_ready
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from agent_research.research.services.store import ResearchStore
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.run_research_offline import fixed_rail_providers

OWNER = UUID("00000000-0000-0000-0000-000000000001")
TOKEN = "local-fixture-caller"


def fixture_api(sessions: sessionmaker[Session], owner: UUID, token: str) -> FastAPI:
    engine = sessions.kw["bind"]
    return create_app(settings=Settings(_env_file=None),  # type: ignore[unexpected-keyword]
                      readiness_probe=lambda: schema_is_ready(engine), research_store=ResearchStore(sessions),
                      authenticate=lambda supplied: owner if supplied == token else None,
                      submission_limit=LocalSubmissionLimit())


def fixture_worker(store: ResearchStore, *, pause: bool) -> PostgresResearchWorker:
    model, search, extractor, _ = fixed_rail_providers()
    if not pause:
        class SavedSearch:
            def search(self, query: str):
                raise AssertionError("The worker tried to repeat a saved search")

        search = SavedSearch()
    return PostgresResearchWorker(store, model=model, search=search, extractor=extractor,
                                  interrupt_before=["extract"] if pause else None)


def create_fixture_app() -> FastAPI:
    settings = Settings(_env_file=None)  # type: ignore[unexpected-keyword]
    if settings.environment != "test":
        raise ValueError("The fixed release app requires the test environment")
    return fixture_api(create_session_factory(create_database_engine(settings)), OWNER, TOKEN)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seed", "submit", "pause", "resume", "report"])
    parser.add_argument("job", nargs="?")
    parser.add_argument("--key", default="release-rail")
    args = parser.parse_args()
    settings = Settings(_env_file=None)  # type: ignore[unexpected-keyword]
    if settings.environment != "test":
        raise SystemExit("The release fixture requires the test environment.")
    engine = create_database_engine(settings)
    try:
        if args.action == "seed":
            with engine.begin() as connection:
                connection.execute(text("INSERT INTO users (id) VALUES (:owner)"), {"owner": OWNER})
        elif args.action == "pause":
            if not fixture_worker(ResearchStore(create_session_factory(engine)), pause=True).run_once():
                raise SystemExit("The first worker did not claim the test job.")
        elif args.action == "resume":
            with engine.begin() as connection:
                connection.execute(text("UPDATE research_runs SET lease_until = now() WHERE job_id = :job"),
                                   {"job": UUID(args.job)})
            if not fixture_worker(ResearchStore(create_session_factory(engine)), pause=False).run_once():
                raise SystemExit("The second worker did not resume the job.")
        else:
            with httpx.Client(base_url="http://127.0.0.1:8000", headers={"Authorization": f"Bearer {TOKEN}"},
                              timeout=5, trust_env=False) as client:
                if args.action == "submit":
                    reply = client.post("/api/v1/research", json={"query": "When did rail service stop?"},
                                        headers={"Idempotency-Key": args.key})
                    reply.raise_for_status()
                    print(reply.json()["job_id"])
                else:
                    reply = client.get(f"/api/v1/research/{UUID(args.job)}/report")
                    reply.raise_for_status()
                    report = reply.json()
                    if (report["report"]["version"] != 1 or not report["citations"]
                            or report["execution_metadata"]["search_count"] != 1):
                        raise SystemExit("The job did not return one cited report with one search.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
