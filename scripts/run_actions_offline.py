"""Run fixed research actions on a web page, a local document, and a calculation. No outside calls."""

import argparse
import json
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.agent.nodes.actions import ActionProposal
from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview
from agent_research.research.schemas import ModelUsage, ResearchPlan, SearchResult, Source
from agent_research.research.schemas.documents import InternalDocument
from agent_research.tools.documents import LocalDocuments
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.record_workflow_baseline import HEADERS, local_app, temporary_store
from scripts.run_recovery_offline import local_url
from scripts.run_research_offline import ROOT

OWNER = UUID("00000000-0000-4000-8000-000000000001")
DOCUMENTS = ROOT / "tests" / "fixtures" / "documents" / "local-documents.json"
PAGE = "https://prices.example/basic"
NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)
COMPARE = [
    {"tool": "search", "subquestion_id": "price", "query": "Basic plan price"},
    {"tool": "read_page", "subquestion_id": "price", "url": PAGE},
    {"tool": "read_document", "subquestion_id": "seats", "document_id": "team-seats"},
    {"tool": "calculate", "subquestion_id": "total", "operation": "multiply", "operands": ["12", "5"],
     "unit": "euros"},
    {"tool": "assess"},
]
CASES = {
    "compare": COMPARE,
    "blocked": [*COMPARE[:2], COMPARE[2] | {"document_id": "private-plan"},
                {"tool": "run_python", "subquestion_id": "total"}, {"tool": "assess"}],
    "revise": [COMPARE[2], COMPARE[4]],
}


class FixedActionModel:
    def __init__(self, case: str):
        self.case = case
        self.actions = iter(CASES[case])

    def generate_structured(self, task, schema):
        payload = json.loads(task)
        if schema is ResearchPlan:
            data = {"objective": "Find the monthly total", "sub_questions": [
                {"id": "price", "question": "What does the Basic plan cost per seat?", "priority": "high"},
                {"id": "seats", "question": "How many seats does the team need?"},
                {"id": "total", "question": "What is the monthly total?", "priority": "low"},
            ], "search_queries": [{"query": "Basic plan price", "subquestion_id": "price"}]}
            if self.case == "revise":
                data["sub_questions"] = data["sub_questions"][1:2]
                data["search_queries"][0]["subquestion_id"] = "seats"
        elif schema is ActionProposal:
            data = next(self.actions, {"tool": "assess"})
        elif schema is EvidenceReview:
            data = {"assessments": [
                {"evidence_id": row["evidence_id"], "subquestion_id": key, "relevance": "direct",
                 "credibility": "firsthand", "origin": payload["sources"][row["source_id"]]["title"]}
                for row in payload["evidence"] for key in row["associated_subquestion_ids"]]}
        elif schema is ClaimReviews:
            data = {"reviews": [{"index": claim["index"], "verdict": "supported",
                                 "citation_choices": [row["choice"] for row in claim["citation_options"]]}
                                for claim in payload["claims"]]}
            if "15 seats" in payload["claims"][0]["statement"]:
                data["reviews"][0].update(verdict="contradicted", citation_choices=[])
        else:
            data = {"findings": [{"statement": row["content"], "evidence_ids": [row["evidence_id"]], "confidence": 0.9}
                                 for row in payload["evidence"]]}
            if self.case == "revise" and "rejected_findings" not in payload:
                data["findings"][0]["statement"] = "The field team needs 15 seats."
                print("Draft 1 says 15 seats. The document says 12, so the reviewer rejects it.")
        return data, ModelUsage(provider="fixture", model="fixed-actions", attempt=1, cost_usd=Decimal("0.01"))


class FixedSearch:
    def search(self, query):
        return [SearchResult(title="Basic plan", url=PAGE, snippet="Prices",  # type: ignore[bad-argument-type]
                             provider="fixture", retrieved_at=NOW)]


class FixedPage:
    def extract(self, result):
        return Source(canonical_url=result.url, title=result.title, retrieval_timestamp=NOW,
                      extraction_status="success", content_hash="fixture-page",
                      extracted_content="The Basic plan costs 5 euros per seat each month.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=list(CASES), default="compare")
    case = parser.parse_args().case
    rows = json.loads(DOCUMENTS.read_text(encoding="utf-8"))
    documents = LocalDocuments(InternalDocument.model_validate(row) for row in rows)
    model = FixedActionModel(case)
    with temporary_store(local_url()) as (store, _):
        with store.sessions.begin() as session:
            session.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": OWNER})
        worker = PostgresResearchWorker(store, model=model, quality_review=model, search=FixedSearch(),
                                        extractor=FixedPage(), documents=documents, research_actions=True)
        app = local_app(store, OWNER)
        app.state.documents = documents
        with TestClient(app) as api:
            reply = api.post("/api/v1/research", headers={**HEADERS, "Idempotency-Key": f"actions-{case}"},
                             json={"query": "What will the Basic plan cost our team each month?"})
            reply.raise_for_status()
            worker.run_once()
            path = f"/api/v1/research/{reply.json()['job_id']}"
            status, view = api.get(path, headers=HEADERS).json(), api.get(f"{path}/report", headers=HEADERS).json()
    sources = {row["source_id"]: row for row in view["sources"]}
    cited = {row["evidence_id"]: sources[row["source_id"]] for row in view["citations"]}
    report = view["report"]["data"]
    print(f"Status: {status['status']}")
    for finding in report["key_findings"]:
        source = cited[finding["evidence_ids"][0]]
        print(f"- {finding['statement']}  [{source.get('details', {}).get('kind', 'web')}: {source['title']}]")
    for note in report["limitations"]:
        print(f"Gap: {note}")


if __name__ == "__main__":
    main()
