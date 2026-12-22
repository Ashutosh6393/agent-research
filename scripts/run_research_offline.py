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

from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.db.session import create_session_factory
from agent_research.guardrails.text import markdown_text
from agent_research.llm.openai import OpenAIModelProvider
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest
from agent_research.research.services import ResearchStore
from agent_research.research.services.run import run_research
from agent_research.tools.extraction.reader import PageExtractor
from agent_research.tools.search.normalize import clean_url
from agent_research.tools.search.tavily import create_tavily_provider

ROOT = Path(__file__).resolve().parents[1]
RAIL_URL = "https://rail.example/service-notice"
MAINTENANCE_PATH = "/maintenance-notice"
SECOND_PATH = "/second-notice"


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


class FixedQualityModel:
    def __init__(self, case: str):
        self.case = case

    def invoke_structured(self, task, schema):
        payload = json.loads(task)
        if schema is ResearchPlan:
            data, usage = FixedRailModel().invoke_structured(task, schema)
            plan = ResearchPlan.model_validate(data)
            if self.case == "rail-conflict":
                plan.sub_questions.pop()
            return plan, usage
        if schema is EvidenceReview:
            evidence = payload["evidence"]
            data = {"assessments": [
                {"evidence_id": item["evidence_id"], "subquestion_id": question, "relevance": "direct",
                 "credibility": "firsthand", "origin": payload["sources"][item["source_id"]]["title"]}
                for item in evidence for question in item["associated_subquestion_ids"]
            ]}
            if self.case == "rail-conflict" and len(evidence) >= 2:
                data["conflicts"] = [{"subquestion_id": "q1", "viewpoints": [
                    {"evidence_id": item["evidence_id"], "quote": item["content"]} for item in evidence
                ]}]
        elif schema is FollowUp:
            data = {"queries": [{"subquestion_id": key, "query": query}
                                for key, query in (("q2", "rail maintenance notice"),
                                                   ("q1", "RAIL  SERVICE NOTICE"))
                                if key in payload["missing"]]}
        elif schema is ClaimReviews:
            evidence = {item["evidence_id"]: item["content"] for item in payload["evidence"]}
            data = {"reviews": [
                {"index": index, "verdict": "supported", "citations": [
                    {"evidence_id": key, "quote": evidence[key]} for key in claim["evidence_ids"]
                ]} for index, claim in enumerate(payload["claims"])
            ]}
        else:
            data = {"findings": [
                {"statement": item["content"], "evidence_ids": [item["evidence_id"]], "confidence": 0.9}
                for item in payload["evidence"]
            ] if not payload["disagreements"] else []}
        return data, ModelUsage(provider="fixture", model="rail-quality", attempt=1, cost_usd=Decimal("0.01"))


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


def fixed_rail_providers(case: str = "rail-notice"):
    html = (ROOT / "tests" / "fixtures" / "research" / "rail_notice.html").read_bytes()
    pages = {
        "/service-notice": html,
        MAINTENANCE_PATH: b"<p>Track repairs caused the closure.</p>",
        SECOND_PATH: b"<p>Service stopped on May 4.</p>",
    }

    def search_fixture(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        results = [{"title": "Rail service notice", "url": RAIL_URL}]
        if query == "rail maintenance notice":
            results = [{"title": "Maintenance team notice", "url": f"https://rail.example{MAINTENANCE_PATH}"}]
        elif case == "rail-conflict":
            results.append({"title": "Station manager notice", "url": f"https://rail.example{SECOND_PATH}"})
        return httpx.Response(200, json={"results": results})

    search = create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(search_fixture))
    extractor = PageExtractor(
        resolver=lambda _: ["93.184.216.34"], read_text=read_fixture,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, headers={"Content-Type": "text/html"},
                                                                    content=pages[request.url.path])),
    )
    quality = OpenAIModelProvider(client=FixedQualityModel(case)) if case != "rail-notice" else None
    model = quality or OpenAIModelProvider(client=FixedRailModel())
    return model, search, extractor, quality


def run_demo(store: ResearchStore, owner: UUID, job: UUID, *, case: str = "rail-notice") -> str:
    model, search, extractor, quality = fixed_rail_providers(case)
    result = run_research(owner, job, store=store, model=model, search=search, extractor=extractor,
                          quality_review=quality)
    if result.report is None:
        raise RuntimeError(f"Local report could not be saved: {', '.join(result.issues)}")
    report = store.read_report(owner, job, result.report.version)
    request = store.get_job(owner, job).request
    sources = {source.source_id: source for source in store.list_sources(owner, job)}
    source_links = {key: clean_url(str(sources[key].canonical_url)) for key in report.data.sources}
    if request and request.output_format == "json":
        return json.dumps({"report": report.model_dump(mode="json"),
                           "sources": [sources[key].model_dump(mode="json", exclude={"extracted_content"})
                                       for key in report.data.sources if source_links[key] is not None]}, indent=2)
    data = report.data
    lines = [f"# {markdown_text(data.title)}", "", markdown_text(data.executive_summary),
             "", "## Method", "", markdown_text(data.methodology),
             "", "## Findings", ""]
    evidence_ids = {item.evidence_id: item.source_id for item in store.list_evidence(owner, job)}
    source_order = {key: index for index, key in enumerate(data.sources, start=1)}
    for finding in data.key_findings:
        refs = sorted({source_order[evidence_ids[key]] for key in finding.evidence_ids})
        citations = " ".join(f"[{ref}]" for ref in refs)
        lines.append(f"- {markdown_text(finding.statement)} {citations}")
        lines.extend(f"  - {markdown_text(note)}" for note in finding.limitations)
    if data.disagreements:
        lines.extend(["", "## Disagreements", ""])
        for conflict in data.disagreements:
            for side in conflict.viewpoints:
                refs = sorted({source_order[evidence_ids[key]] for key in side.evidence_ids})
                lines.append(f"- {markdown_text(side.statement)} " + " ".join(f"[{ref}]" for ref in refs))
    lines.extend(["", "## Limits", "", *(f"- {markdown_text(note)}" for note in data.limitations),
                  "", "## Sources", ""])
    for key, index in source_order.items():
        title = markdown_text(sources[key].title)
        link = source_links[key]
        lines.append(f"{index}. [{title}](<{link}>)" if link else f"{index}. {title}")
    lines.extend(["", "## Conclusion", "", markdown_text(data.conclusion), "", f"Saved report version {report.version}."])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["rail-notice", "rail-follow-up", "rail-conflict"], required=True)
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
        print(run_demo(store, owner, job.id, case=args.case))
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(name, cascade=True))
        admin.dispose()


if __name__ == "__main__":
    main()
