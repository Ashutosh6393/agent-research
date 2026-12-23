import argparse
import logging
from collections.abc import Callable
from importlib.util import find_spec
from signal import SIGINT, SIGTERM, signal
from threading import Event, Thread

from pydantic import SecretStr, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from agent_research.config import Settings
from agent_research.db.session import create_database_engine, create_session_factory, schema_is_ready
from agent_research.deployment.health import worker_health, write_heartbeat
from agent_research.llm.cloudflare import create_cloudflare_router
from agent_research.observability.export import configured_observer
from agent_research.reliability.breaker import PostgresProviderBreaker
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import PageExtractor
from agent_research.tools.search.tavily import create_tavily_provider
from agent_research.workers.postgres import PostgresResearchWorker

logger = logging.getLogger(__name__)


def provider_settings(settings: Settings) -> SecretStr:
    key = settings.tavily_api_key
    if not key or not key.get_secret_value().strip():
        raise ValueError("AGENT_RESEARCH_TAVILY_API_KEY is required")
    return key


def serve(worker: PostgresResearchWorker, stop: Event, ready: Callable[[], bool], *, poll_seconds: float = 1) -> None:
    while not stop.is_set():
        try:
            if ready() and not stop.is_set() and worker.run_once():
                continue
        except SQLAlchemyError:
            logger.warning("worker_database_unavailable")
        stop.wait(poll_seconds)


def heartbeat(stop: Event) -> None:
    while not stop.is_set():
        write_heartbeat()
        stop.wait(5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthcheck", action="store_true")
    if parser.parse_args().healthcheck:
        return int(worker_health() != "ok")

    logging.basicConfig(level=logging.INFO)
    try:
        settings = Settings(_env_file=None)  # type: ignore[unexpected-keyword]
        key = provider_settings(settings)
        if find_spec("trafilatura") is None:
            raise ValueError("The worker requires the Trafilatura package")
        engine = create_database_engine(settings)
        recorder = None
        try:
            store = ResearchStore(create_session_factory(engine), settings=settings)
            router = create_cloudflare_router(settings, breaker=PostgresProviderBreaker(store.sessions))
            recorder = configured_observer(settings, service_name="agent-research-worker")
            worker = PostgresResearchWorker(store, router=router, search=create_tavily_provider(api_key=key),
                                            extractor=PageExtractor(), quality_review=router.primary.client,
                                            observer=recorder)
            stop = Event()
            heartbeat_stop = Event()
            signal(SIGTERM, lambda *_: stop.set())
            signal(SIGINT, lambda *_: stop.set())
            pulse = Thread(target=heartbeat, args=(heartbeat_stop,), daemon=True)
            pulse.start()
            try:
                serve(worker, stop, lambda: schema_is_ready(engine))
            finally:
                heartbeat_stop.set()
                pulse.join()
        finally:
            try:
                if recorder is not None:
                    recorder.close()
            finally:
                engine.dispose()
    except ValidationError:
        logger.error("worker_settings_invalid")
        return 1
    except ValueError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
