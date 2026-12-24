"""Compare three search strategies on a small, reviewed question set."""

import argparse
import json
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.agent.state import RunLimits, SearchStrategy
from agent_research.config import Settings
from agent_research.db.session import create_session_factory
from agent_research.evaluation.dataset import load_dataset
from agent_research.evaluation.pilot import STRATEGIES, pilot_ceiling
from agent_research.evaluation.runner import CandidateReport, evaluate_report
from agent_research.llm.cloudflare import create_cloudflare_router
from agent_research.llm.router import RouteEvent
from agent_research.research.schemas import ResearchRequest
from agent_research.research.services.run import run_research
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import PageExtractor
from agent_research.tools.search.tavily import create_tavily_provider
from scripts.run_recovery_offline import local_url
from scripts.run_research_offline import ROOT

DATASET = ROOT / "scripts" / "fixtures" / "benchmark-pilot-v2.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model-cap", required=True, help="Conservative model spend ceiling per report")
    parser.add_argument("--search-cap", required=True, help="Conservative Tavily spend ceiling per call")
    parser.add_argument("--max-searches", default=4, type=int)
    parser.add_argument("--dataset", default=DATASET, type=Path)
    parser.add_argument("--case", help="Run only the case with this ID")
    parser.add_argument("--strategy", choices=STRATEGIES, help="Run only this search strategy")
    parser.add_argument("--source-domain", help="Restrict searches to this exact public host name")
    parser.add_argument("--no-retry", action="store_true", help="Disable repeat calls and model fallback")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    cases = [case for case in dataset.cases if args.case is None or case.id == args.case]
    if not cases:
        parser.error("The selected case is not in the dataset")
    strategies: tuple[SearchStrategy, ...] = (args.strategy,) if args.strategy else STRATEGIES
    if any(not case.sources or any((ref.url.host or "").endswith((".example", ".test", ".invalid"))
                                   for ref in case.sources) for case in cases):
        parser.error("Use reviewed cases with public reference sources")
    try:
        model_cap = Decimal(args.model_cap)
        ceiling = pilot_ceiling(len(cases), model_cap, Decimal(args.search_cap), args.max_searches,
                                strategies=strategies)
    except (InvalidOperation, ValueError) as error:
        parser.error(str(error))
    question_label = "question" if len(cases) == 1 else "questions"
    strategy_label = "strategy" if len(strategies) == 1 else "strategies"
    print(f"{dataset.version}: {len(cases)} {question_label}, {len(strategies)} {strategy_label}, "
          f"reserved ceiling ${ceiling:.2f}.")
    if not args.live:
        return

    settings = Settings()
    if not settings.cloudflare_api_token or not settings.tavily_api_key:
        parser.error("Set the Cloudflare API token and Tavily API key in your local environment")
    if args.output is None:
        parser.error("Set --output to a new local file to keep the results")
    try:
        router = create_cloudflare_router(settings)
        if args.no_retry:
            router.allow_recovery = False
        search = create_tavily_provider(api_key=settings.tavily_api_key, basic_only=True,
                                        include_domains=(args.source_domain,) if args.source_domain else ())
    except ValueError as error:
        parser.error(str(error))
    main_limits = [settings.cloudflare_openai_max_call_usd]
    if not args.no_retry:
        main_limits.append(settings.cloudflare_xai_max_call_usd)
    max_main = max((limit for limit in main_limits if limit is not None), default=Decimal(0))
    final_limit = settings.cloudflare_final_review_max_call_usd if router.final_review else max_main
    if final_limit is None or model_cap > settings.max_budget_usd or 5 * max_main + final_limit > model_cap:
        parser.error("The report cap must allow five standard calls and one final review")
    url = local_url()
    events: list[RouteEvent] = []
    previous_observer = router.on_event

    def record(event: RouteEvent) -> None:
        events.append(event)
        previous_observer(event)

    router.on_event = record
    schema = f"benchmark_{uuid4().hex}"
    admin = create_engine(url, hide_parameters=True)
    engine = create_engine(url.update_query_dict({"options": f"-csearch_path={schema}"}), hide_parameters=True)
    with args.output.open("x", encoding="utf-8") as output:
        try:
            with admin.begin() as connection:
                connection.execute(CreateSchema(schema))
            config = Config(str(ROOT / "alembic.ini"))
            with engine.begin() as connection:
                config.attributes["connection"] = connection
                command.upgrade(config, "head")
                owner = uuid4()
                connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner})
            store = ResearchStore(create_session_factory(engine), settings=settings)
            extractor = PageExtractor()
            for case in cases:
                for strategy in strategies:
                    events.clear()
                    job = store.create_job(owner, ResearchRequest(query=case.question, max_iterations=2,
                                                                  max_budget_usd=model_cap))
                    started = monotonic()
                    result = run_research(owner, job.id, store=store, search=search, extractor=extractor,
                                          router=router, quality_review=router.primary.client,
                                          limits=RunLimits(searches=1 if strategy == "broad" else args.max_searches),
                                          search_strategy=strategy)
                    elapsed = monotonic() - started
                    execution = store.get_job(owner, job.id).execution
                    usage = store.list_usage(owner, job.id)
                    row = {
                        "dataset": dataset.version, "case": case.id, "strategy": strategy,
                        "source_domain": args.source_domain,
                        "outcome": result.outcome, "issues": result.issues, "seconds": round(elapsed, 3),
                        "execution": execution.model_dump(mode="json") if execution else None,
                        "usage": [item.model_dump(mode="json") for item in usage],
                        "model_events": [{**asdict(event), "reserved_usd": str(event.reserved_usd)
                                          if event.reserved_usd is not None else None} for event in events],
                        "ceiling_usd": str(ceiling),
                    }
                    if result.report:
                        candidate = CandidateReport(report=result.report.data, evidence=store.list_evidence(owner, job.id),
                                                    sources=store.list_sources(owner, job.id))
                        row["candidate"] = candidate.model_dump(mode="json", exclude={"sources": {"__all__": {
                            "extracted_content"}}})
                        row["scores"] = {
                            key: score.model_dump(mode="json") for key, score in evaluate_report(
                                case, candidate.report, candidate.evidence, candidate.sources).items()
                        }
                    print(json.dumps(row), file=output, flush=True)
                    if result.outcome not in {"completed", "partial"}:
                        raise SystemExit(f"Stopped after {case.id} / {strategy}. See the saved run for details.")
        finally:
            engine.dispose()
            with admin.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True, if_exists=True))
            admin.dispose()


if __name__ == "__main__":
    main()
