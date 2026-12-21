"""Run a saved rail notice through the research workflow with no outside calls."""

import argparse
import json
import os
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from agent_research.db.session import create_session_factory
from agent_research.llm.openai import OpenAIModelProvider
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest
from agent_research.research.services import ResearchStore
from agent_research.research.services.run import run_research
from agent_research.tools.extraction.reader import PageExtractor
from agent_research.tools.search.tavily import create_tavily_provider

ROOT = Path(__file__).resolve().parents[1]
RAIL_URL = "https://rail.example/service-notice"


class FixedRailModel:
    def invoke_structured(self, task, schema):
        if schema is ResearchPlan:
            data = {
                "objective": "Check what the notice confirms",
                "sub_questions": [
                    {"id": "q1", "question": "When did service stop?"},
                    {"id": "q2", "question": "Why did service stop?"},
                ],
                "search_queries": [{"query": "rail service notice", "subquestion_id": "q1"}],
            }
        else:
            evidence = json.loads(task)["evidence"][0]
            data = {"findings": [{
                "statement": "Service stopped on May 3.", "evidence_ids": [evidence["evidence_id"]],
                "confidence": 0.9, "limitations": ["The cause was not established."],
            }]}
        return data, ModelUsage(provider="fixture", model="rail-fixture", attempt=1, cost_usd=Decimal("0.01"))


class FixtureParagraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_paragraph = False
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.in_paragraph = True

    def handle_endtag(self, tag):
        if tag == "p":
            self.in_paragraph = False

    def handle_data(self, data):
        if self.in_paragraph:
            self.text.append(data)


def read_fixture(html: str) -> str:
    parser = FixtureParagraphs()
    parser.feed(html)
    return " ".join(parser.text)


def run_demo(store: ResearchStore, owner: UUID, job: UUID) -> str:
    html = (ROOT / "tests" / "fixtures" / "research" / "rail_notice.html").read_bytes()
    search = create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"results": [{
            "title": "Rail service notice", "url": RAIL_URL, "content": "Service update",
        }]})
    ))
    extractor = PageExtractor(
        resolver=lambda _: ["93.184.216.34"], read_text=read_fixture,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, headers={"Content-Type": "text/html"},
                                                              content=html)),
    )
    result = run_research(owner, job, store=store, model=OpenAIModelProvider(client=FixedRailModel()),
                          search=search, extractor=extractor)
    if result.report is None:
        raise RuntimeError(f"Local report could not be saved: {', '.join(result.issues)}")
    report = store.read_report(owner, job, result.report.version)
    request = store.get_job(owner, job).request
    sources = {source.source_id: source for source in store.list_sources(owner, job)}
    if request and request.output_format == "json":
        return json.dumps({"report": report.model_dump(mode="json"),
                           "sources": [sources[key].model_dump(mode="json", exclude={"extracted_content"})
                                       for key in report.data.sources]}, indent=2)
    data = report.data
    lines = [f"# {data.title}", "", data.executive_summary, "", "## Method", "", data.methodology,
             "", "## Findings", ""]
    evidence_ids = {item.evidence_id: item.source_id for item in store.list_evidence(owner, job)}
    source_order = {key: index for index, key in enumerate(data.sources, start=1)}
    for finding in data.key_findings:
        refs = sorted({source_order[evidence_ids[key]] for key in finding.evidence_ids})
        citations = " ".join(f"[{ref}]" for ref in refs)
        lines.append(f"- {finding.statement} {citations}")
        lines.extend(f"  - {note}" for note in finding.limitations)
    lines.extend(["", "## Limits", "", *(f"- {note}" for note in data.limitations), "", "## Sources", ""])
    lines.extend(f"{index}. [{sources[key].title}]({sources[key].canonical_url})"
                 for key, index in source_order.items())
    lines.extend(["", "## Conclusion", "", data.conclusion, "", f"Saved report version {report.version}."])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["rail-notice"], required=True)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args()
    address = os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL")
    if not address:
        parser.error("Set AGENT_RESEARCH_TEST_DATABASE_URL to the dedicated local database.")
    url = make_url(address)
    if url.host not in {"127.0.0.1", "localhost", "::1"} or url.database != "agent_research_test" or url.query:
        parser.error("Use the dedicated agent_research_test database on localhost without URL options.")
    name = f"phase3_demo_{uuid4().hex}"
    admin = create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(CreateSchema(name))
    engine = create_engine(url.update_query_dict({"options": f"-csearch_path={name}"}), hide_parameters=True)
    try:
        config = Config(str(ROOT / "alembic.ini"))
        owner = uuid4()
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            connection.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": owner})
        store = ResearchStore(create_session_factory(engine))
        job = store.create_job(owner, ResearchRequest(query="What does the rail notice confirm?",
                                                      output_format=args.format))
        print(run_demo(store, owner, job.id))
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(name, cascade=True))
        admin.dispose()


if __name__ == "__main__":
    main()
