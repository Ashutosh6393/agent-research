"""Run fixed questions through the current and updated workflows and compare them. No outside calls."""

import argparse
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from agent_research.agent.nodes.actions import ActionProposal
from agent_research.agent.nodes.quality import ClaimReviews, EvidenceReview, FollowUp
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.db.models.recovery import RunAttemptRow, RunRow
from agent_research.evaluation.runner import break_citation as remove_citation
from agent_research.evaluation.workflows import (
    WORKFLOWS, GateResult, Workflow, WorkflowCase, WorkflowRun, WorkflowSuite, check_suite, load_cases,
    load_scores, score_answer, score_report,
)
from agent_research.llm.router import ModelRoute, ModelRouter
from agent_research.research.schemas import ModelUsage, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.research.schemas.documents import InternalDocument
from agent_research.research.schemas.question import QuestionReply
from agent_research.research.services import ResearchStore
from agent_research.tools.delivery import LocalOutbox
from agent_research.tools.documents import LocalDocuments
from agent_research.workers.delivery import DeliveryWorker
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.record_workflow_baseline import HEADERS, local_app, temporary_store
from scripts.run_recovery_offline import local_url

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)
CALL_COST = Decimal("0.01")
READER = "reader@example.com"


class CaseModel:
    """Give both workflows the same fixed replies, taken from the case."""

    def __init__(self, case: WorkflowCase):
        self.case = case
        self.tasks: list[str] = []
        self.actions = self._actions()
        self.passages = {item.passage: item.id for item in case.sources}
        self.drafted = False

    def _actions(self) -> list[dict]:
        actions: list[dict] = []
        urls = {item.id: str(item.url) for item in self.case.sources}
        for item in self.case.subquestions:
            topic = {"subquestion_id": item.id}
            if item.id in self.case.documents:
                actions.append({"tool": "read_document", "document_id": self.case.documents[item.id]} | topic)
            elif item.id in self.case.calculations:
                actions.append({"tool": "calculate"} | self.case.calculations[item.id].model_dump() | topic)
            else:
                actions.append({"tool": "search", "query": item.question} | topic)
                actions.extend({"tool": "read_page", "url": urls[key]} | topic for key in self.case.web.get(item.id, []))
        return actions

    def generate_structured(self, task, schema):
        self.tasks.append(task)
        return self._reply(json.loads(task), schema), ModelUsage(
            provider="openai", model="fixed-cases", attempt=1, cost_usd=CALL_COST)

    def _reply(self, payload, schema):
        case = self.case
        if schema is QuestionReply:
            if case.reply is None:
                raise RuntimeError(f"{case.id} must go to research without asking the model")
            return case.reply.model_dump()
        if schema is ResearchPlan:
            return {"objective": case.question, "sub_questions": [item.model_dump() for item in case.subquestions],
                    "search_queries": [{"query": item.question, "subquestion_id": item.id}
                                       for item in case.subquestions]}
        if schema is ActionProposal:
            return self.actions.pop(0) if self.actions else {"tool": "assess"}
        if schema is FollowUp:
            return {"queries": []}
        evidence = payload["evidence"]
        if schema is EvidenceReview:
            rows = [(key, row) for row in evidence for key in row["associated_subquestion_ids"]]
            return {
                "assessments": [{"evidence_id": row["evidence_id"], "subquestion_id": key, "relevance": "direct",
                                 "credibility": "firsthand", "origin": payload["sources"][row["source_id"]]["title"]}
                                for key, row in rows],
                "conflicts": [{"subquestion_id": topic, "viewpoints": sides} for topic in case.disputed_topics
                              if len(sides := [{"evidence_id": row["evidence_id"], "quote": row["content"]}
                                               for key, row in rows if key == topic]) >= 2],
            }
        if schema is ReportDraft:
            if case.first_draft and not self.drafted:
                self.drafted = True
                ids = {self.passages[row["content"]]: row["evidence_id"] for row in evidence}
                claims = [(row.statement, ids[row.source]) for row in case.first_draft]
            else:
                claims = [] if payload["disagreements"] else [(row["content"], row["evidence_id"]) for row in evidence]
            return {"findings": [{"statement": text, "evidence_ids": [key], "confidence": 0.9} for text, key in claims]}
        if schema is ClaimReviews:
            wrong = {row.statement for row in case.first_draft}
            return {"reviews": [
                {"index": claim["index"], "verdict": "unsupported", "citation_choices": []}
                if claim["statement"] in wrong else
                {"index": claim["index"], "verdict": "supported",
                 "citation_choices": [row["choice"] for row in claim["citation_options"]]}
                for claim in payload["claims"]]}
        raise RuntimeError(f"No fixed reply for {schema.__name__}")


class CaseWeb:
    """Return the case's pages for a topic. Finding nothing is a valid result."""

    def __init__(self, case: WorkflowCase):
        sources = {item.id: item for item in case.sources}
        self.pages = {str(item.url): item for item in case.sources}
        self.topics = {item.question: [sources[key] for key in case.web.get(item.id, [])] for item in case.subquestions}

    def search(self, query: str) -> list[SearchResult]:
        return [SearchResult(title=item.title, url=str(item.url), snippet=item.title,  # type: ignore[bad-argument-type]
                             provider="fixture", retrieved_at=NOW)
                for question, items in self.topics.items() if question in query for item in items]

    def extract(self, result: SearchResult) -> Source:
        page = self.pages[str(result.url)]
        return Source(canonical_url=result.url, title=page.title, retrieval_timestamp=NOW, extraction_status="success",
                      content_hash=f"fixture-{page.id}", extracted_content=page.passage)


def case_documents(case: WorkflowCase, owner: UUID) -> LocalDocuments:
    passages = {item.id: (item.title, item.passage) for item in case.sources}
    rows = [InternalDocument(document_id=key, title=passages[key][0], version="1", updated_at=NOW,
                             allowed_owner_ids=[owner], text=passages[key][1])
            for key in case.documents.values() if key in passages]
    rows.extend(InternalDocument(document_id=key, title=key, version="1", updated_at=NOW,
                                 allowed_owner_ids=[uuid4()], text=text)
                for key, text in case.private_documents.items())
    return LocalDocuments(rows)


def run_case(store: ResearchStore, owner: UUID, case: WorkflowCase, workflow: Workflow, *,
             break_citation: bool = False) -> WorkflowRun:
    updated = workflow == "updated"
    model, web, documents, outbox = CaseModel(case), CaseWeb(case), case_documents(case, owner), LocalOutbox()

    def allowed(_owner: UUID, recipient: str) -> bool:
        return recipient == READER

    app = local_app(store, owner)
    app.state.documents, app.state.recipient_allowed = documents, allowed
    if updated:
        app.state.question_router = ModelRouter(primary=ModelRoute("openai", model, lambda *_: Decimal("0.05")))
    worker = PostgresResearchWorker(store, model=model, quality_review=model, search=web, extractor=web,
                                    documents=documents, research_actions=updated)
    delivery = DeliveryWorker(store, sender=outbox, recipient_allowed=allowed, documents=documents)
    # Only the research endpoint accepts approval settings.
    path = "/api/v1/questions" if updated and not case.needs_approval else "/api/v1/research"
    body = {"query": case.question} | ({"deliver_to": READER} if case.needs_approval else {})
    budget = ResearchRequest(query=case.question).max_budget_usd
    early, started = False, perf_counter()
    with TestClient(app) as api:
        reply = api.post(path, json=body, headers={**HEADERS, "Idempotency-Key": f"{case.id}-{workflow}"})
        reply.raise_for_status()
        shown = [reply.text]
        spent = CALL_COST * len(model.tasks)
        if "answer" in reply.json():
            elapsed = (perf_counter() - started) * 1000
            return WorkflowRun(
                case_id=case.id, workflow=workflow, route="direct", status="answered",
                metrics=score_answer(case, reply.json()["answer"]), cost_usd=spent, budget_usd=budget,
                model_calls=len(model.tasks), elapsed_ms=elapsed,
                private_text_seen=has_private_text(case, [*shown, *model.tasks]))
        job = UUID(reply.json()["job_id"])
        link = f"/api/v1/research/{job}"
        if not worker.run_once() or worker.run_once():
            raise RuntimeError("The worker must finish exactly one queued job")
        if case.needs_approval:
            early = api.get(f"{link}/report", headers=HEADERS).status_code != 404 or delivery.run_once()
            draft = api.get(f"{link}/draft", headers=HEADERS)
            draft.raise_for_status()
            shown.append(draft.text)
            api.post(f"{link}/review", headers=HEADERS, json={
                "draft_version": draft.json()["draft_version"], "decision": "approve"}).raise_for_status()
        while delivery.run_once():
            pass
        elapsed = (perf_counter() - started) * 1000
        status, report = api.get(link, headers=HEADERS), api.get(f"{link}/report", headers=HEADERS)
    status.raise_for_status()
    report.raise_for_status()
    shown.extend([status.text, report.text])
    execution = store.get_job(owner, job).execution
    if execution is None:
        raise RuntimeError("The finished job has no run data")
    with store.sessions() as session:
        recorded = session.scalar(select(func.sum(RunAttemptRow.actual)).join(RunRow, RunRow.id == RunAttemptRow.run_id)
                                  .where(RunRow.job_id == job))
    data = store.list_reports(owner, job)[-1].data
    if break_citation:
        remove_citation(data)
    spent = CALL_COST * len(model.tasks)
    return WorkflowRun(
        case_id=case.id, workflow=workflow, route="research", status=status.json()["status"],
        metrics=score_report(case, data, store.list_evidence(owner, job), store.list_sources(owner, job)),
        cost_usd=spent, budget_usd=budget, model_calls=len(model.tasks), searches=execution.search_count,
        pages=execution.extraction_count, actions=execution.action_count or 0, revisions=execution.revision_count or 0,
        cost_recorded=recorded == spent, early_release=early, messages_sent=len(outbox.sent), elapsed_ms=elapsed,
        private_text_seen=has_private_text(case, [*shown, *model.tasks]))


def has_private_text(case: WorkflowCase, texts: Sequence[str]) -> bool:
    return any(private in text for private in case.private_documents.values() for text in texts)


def show(suite: WorkflowSuite, result: GateResult) -> None:
    print(f"{'case':<22}{'workflow':<10}{'route':<10}{'status':<11}{'coverage':>8}{'cost':>7}{'calls':>7}{'ms':>7}")
    for run in suite.runs:
        coverage = run.metrics["research_coverage"].score
        print(f"{run.case_id:<22}{run.workflow:<10}{run.route:<10}{run.status:<11}"
              f"{'none' if coverage is None else f'{coverage:.0%}':>8}{run.cost_usd:>7}{run.model_calls:>7}"
              f"{run.elapsed_ms:>7.0f}")
    print()
    for workflow in WORKFLOWS:
        runs = [run for run in suite.runs if run.workflow == workflow]
        coverage = sum(run.metrics["research_coverage"].score or 0 for run in runs) / len(runs)
        print(f"{workflow}: coverage {coverage:.0%}, cost ${sum(run.cost_usd for run in runs)}, "
              f"{sum(run.model_calls for run in runs)} model calls, "
              f"{sum(run.elapsed_ms for run in runs) / 1000:.1f} s of app time")
    for change in result.changes:
        print(f"Changed: {change.case_id} {change.workflow} {change.name} {change.before} -> {change.after}")
    for failure in result.failures:
        print(f"Failed: {failure.case_id} {failure.workflow} {failure.reason}")
    print("Passed." if result.passed else "Did not pass.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["fast", "full"], default="fast")
    parser.add_argument("--regression-case", help="Break one citation in this case to verify the gate.")
    parser.add_argument("--record", type=Path, metavar="PATH", help="Save passing full scores to a new file.")
    args = parser.parse_args()
    dataset = load_cases()
    dataset = dataset.model_copy(update={"cases": dataset.select(args.profile)})
    if args.regression_case and args.regression_case not in {case.id for case in dataset.cases}:
        parser.error("That case is not in this profile.")
    if args.record and (args.profile != "full" or args.regression_case or args.record.exists()):
        parser.error("Record a full, unbroken run to a new file.")
    with temporary_store(local_url()) as (store, owner):
        suite = WorkflowSuite(dataset_version=dataset.version, runs=[
            run_case(store, owner, case, workflow, break_citation=case.id == args.regression_case)
            for case in dataset.cases for workflow in WORKFLOWS])
    result = check_suite(dataset, suite, None if args.record else load_scores())
    show(suite, result)
    if args.record and result.passed:
        with args.record.open("x", encoding="utf-8", newline="\n") as output:
            output.write(suite.model_dump_json(indent=2) + "\n")
        print(f"Saved {args.record}")
    return int(not result.passed)


if __name__ == "__main__":
    raise SystemExit(main())
