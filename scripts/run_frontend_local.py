"""Run the screens with a real Keycloak sign-in.

By default every question gets the same sample report and nothing calls a paid service.
`--live` uses the Tavily and Cloudflare keys in .env. Each question then costs real money.
Needs Docker and the test database and Redis addresses. All data is deleted when it stops.
The two test people are in scripts/fixtures/frontend-realm.json.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from secrets import token_urlsafe
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

import httpx
import uvicorn
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.deployment.api import create_service
from agent_research.llm.cloudflare import create_cloudflare_router
from agent_research.reliability.breaker import PostgresProviderBreaker
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import PageExtractor
from agent_research.tools.search.tavily import create_tavily_provider
from agent_research.workers.__main__ import provider_settings, serve
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.record_workflow_baseline import temporary_store
from scripts.run_recovery_offline import local_url
from scripts.run_research_offline import fixed_rail_providers

ROOT = Path(__file__).resolve().parents[1]
REALM = ROOT / "scripts" / "fixtures" / "frontend-realm.json"
KEYCLOAK = "agent-research-frontend-keycloak"
IMAGE = "quay.io/keycloak/keycloak:26.8.4"
ISSUER = "http://127.0.0.1:58082/realms/agent-research-frontend"
API_PORT, SCREEN_PORT = 58083, 8501


def wait_for(url: str, seconds: int = 240) -> None:
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        try:
            if httpx.get(url, timeout=3, trust_env=False).is_success:
                return
        except httpx.HTTPError:
            pass
        sleep(1)
    raise RuntimeError(f"Nothing answered at {url}")


def secrets_file(folder: str) -> Path:
    client = json.loads(REALM.read_text(encoding="utf-8"))["clients"][1]
    path = Path(folder) / "secrets.toml"
    path.write_text(f'''[auth]
redirect_uri = "http://localhost:{SCREEN_PORT}/oauth2callback"
cookie_secret = "{token_urlsafe(32)}"
client_id = "{client["clientId"]}"
client_secret = "{client["secret"]}"
server_metadata_url = "{ISSUER}/.well-known/openid-configuration"
expose_tokens = ["access"]
client_kwargs = {{ scope = "openid profile", code_challenge_method = "S256" }}
''', encoding="utf-8")
    return path


def sample_worker(store: ResearchStore) -> PostgresResearchWorker:
    model, search, extractor, _ = fixed_rail_providers()
    return PostgresResearchWorker(store, model=model, search=search, extractor=extractor)


def live_worker(store: ResearchStore, settings: Settings) -> PostgresResearchWorker:
    """Match the production worker. Building it checks the settings and calls nothing."""
    key = provider_settings(settings)
    router = create_cloudflare_router(settings, breaker=PostgresProviderBreaker(store.sessions))
    return PostgresResearchWorker(store, router=router, search=create_tavily_provider(api_key=key),
                                  extractor=PageExtractor(), quality_review=router.primary.client)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use real search and models. This costs money.")
    live = parser.parse_args().live
    redis = os.environ.get("AGENT_RESEARCH_TEST_REDIS_URL")
    if not redis:
        raise SystemExit("Set AGENT_RESEARCH_TEST_REDIS_URL first.")
    stop = Event()
    with temporary_store(local_url()) as (store, _), tempfile.TemporaryDirectory() as folder:
        if live:
            providers = Settings(_env_file=ROOT / ".env")  # type: ignore[unexpected-keyword]
            store = ResearchStore(store.sessions, settings=providers)
            worker = live_worker(store, providers)
        else:
            worker = sample_worker(store)
        subprocess.run(["docker", "run", "--rm", "-d", "--name", KEYCLOAK, "--pull", "never",
                        "-e", "JAVA_OPTS_KC_HEAP=-Xms64m -Xmx512m", "-p", "127.0.0.1:58082:8080", "-v", f"{REALM}:/opt/keycloak/data/import/realm.json:ro",
                        IMAGE, "start-dev", "--import-realm"], check=True, stdout=subprocess.DEVNULL)
        server = threads = None
        try:
            # Keycloak can need several minutes when the computer is short of memory.
            wait_for(f"{ISSUER}/.well-known/openid-configuration", seconds=600)
            engine = store.sessions.kw["bind"]
            with engine.begin() as connection:
                for person in json.loads(REALM.read_text(encoding="utf-8"))["users"]:
                    user = uuid4()
                    connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": user})
                    connection.execute(text("INSERT INTO oidc_identities (issuer, subject, user_id) VALUES (:i, :s, :u)"),
                                       {"i": ISSUER, "s": person["id"], "u": user})
            settings = Settings(_env_file=None, environment="production", redis_url=redis, oidc_issuer=ISSUER,  # type: ignore[unexpected-keyword]
                                oidc_audience="agent-research-api",
                                database_url=engine.url.render_as_string(hide_password=False))
            server = uvicorn.Server(uvicorn.Config(create_service(settings=settings), host="127.0.0.1", port=API_PORT,
                                                   access_log=False, log_level="warning"))
            threads = [Thread(target=server.run),
                       # The pause leaves time to see a job waiting.
                       Thread(target=serve, args=(worker, stop, lambda: True), kwargs={"poll_seconds": 1 if live else 4})]
            for thread in threads:
                thread.start()
            wait_for(f"http://127.0.0.1:{API_PORT}/health/live")
            print("LIVE: questions cost real money." if live else "DEMO: every question gets the same sample report.")
            print(f"Open http://localhost:{SCREEN_PORT} (press Ctrl+C to stop)", flush=True)
            return subprocess.run(
                [sys.executable, "-m", "streamlit", "run", "src/agent_research/frontend/app.py",
                 "--server.port", str(SCREEN_PORT), "--server.address", "localhost",
                 "--secrets.files", str(secrets_file(folder))],
                cwd=ROOT, env=os.environ | {"AGENT_RESEARCH_API_URL": f"http://127.0.0.1:{API_PORT}",
                                             "AGENT_RESEARCH_DEMO": "" if live else "true"}).returncode
        except KeyboardInterrupt:
            return 0
        finally:
            stop.set()
            if server is not None:
                server.should_exit = True
            for thread in threads or []:
                thread.join(timeout=20)
            subprocess.run(["docker", "stop", KEYCLOAK], check=False, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())
