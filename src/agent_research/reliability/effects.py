from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ValidationError

from agent_research.agent.state import JsonRecord, WorkflowStop
from agent_research.observability.model_calls import observe_model
from agent_research.observability.runtime import observer
from agent_research.research.interfaces import ContentExtractor, DocumentReader, SearchProvider, StructuredModelProvider
from agent_research.research.repositories import ResearchRepository
from agent_research.research.schemas import Evidence, ModelUsage, ResearchPlan, SearchResult, Source
from agent_research.research.schemas.documents import DocumentInfo, DocumentText
from agent_research.research.schemas.planning import PlannedQuery
from agent_research.research.schemas.storage import StoredPlan, StoredSearch
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import ExtractionFailure
from agent_research.tools.search.tavily import SearchFailure

from .errors import FailureCode, Operation, ProviderFailure
from .journal import ExecutionJournal, RunClaim, json_record


def failure_record(error: ProviderFailure | SearchFailure | ExtractionFailure) -> JsonRecord:
    if isinstance(error, ProviderFailure):
        return json_record.validate_python({
            "failure": str(error.code), "provider": error.provider, "retry_after": error.retry_after,
        })
    return json_record.validate_python({"tool_error": str(error)})


class RunEffects:
    """Replay completed operations when LangGraph repeats an unfinished step."""

    def __init__(self, journal: ExecutionJournal, claim: RunClaim):
        self.journal = journal
        self.claim = claim
        self.prefix = ""
        self.positions: dict[str, int] = defaultdict(int)

    def begin_node(self, name: str, sequence: int) -> None:
        self.prefix = f"{sequence}:{name}"
        self.positions.clear()
        self.check_active(stage=name)

    def check_active(self, *, stage: str | None = None) -> None:
        if not self.journal.renew(self.claim, lease=timedelta(seconds=60), stage=stage):
            raise ProviderFailure(FailureCode.CANCELLED, operation="model", provider="worker")

    def key(self, operation: str) -> str:
        self.positions[operation] += 1
        return f"{self.prefix}:{operation}:{self.positions[operation]}"

    def write(self, operation: str, write: Callable[[ResearchRepository], JsonRecord]) -> JsonRecord:
        return self.journal.commit_step(self.claim, self.key(operation), write)

    def read_tool(self, kind: Operation, call: Callable[[], JsonRecord]) -> JsonRecord:
        self.check_active()
        key = self.key(kind)
        saved = self.journal.read_step(self.claim, key)
        if saved is None:
            try:
                with observer().span(f"provider.{kind}"):
                    saved = call()
            except (ProviderFailure, SearchFailure, ExtractionFailure) as error:
                saved = failure_record(error)
            self.journal.save_step(self.claim, key, saved)
        return self._result(kind, saved)

    def read_pages(self, calls: list[Callable[[], JsonRecord]]) -> list[JsonRecord | ProviderFailure | ExtractionFailure]:
        """Run page reads together. Keys follow the page order, and only this thread uses the database."""
        self.check_active()
        keys = [self.key("page") for _ in calls]
        saved = [self.journal.read_step(self.claim, key) for key in keys]

        def fetch(call: Callable[[], JsonRecord]) -> JsonRecord:
            try:
                with observer().span("provider.page"):
                    return call()
            except (ProviderFailure, ExtractionFailure) as error:
                return failure_record(error)

        missing = [index for index, row in enumerate(saved) if row is None]
        if missing:
            with ThreadPoolExecutor(max_workers=len(missing)) as pool:
                pending = [pool.submit(copy_context().run, fetch, calls[index]) for index in missing]
                fetched = [item.result() for item in pending]
            for index, row in zip(missing, fetched):
                self.journal.save_step(self.claim, keys[index], row)
                saved[index] = row
        results: list[JsonRecord | ProviderFailure | ExtractionFailure] = []
        for row in saved:
            try:
                results.append(self._result("page", row or {}))
            except (ProviderFailure, ExtractionFailure) as error:
                results.append(error)
        return results

    def _result(self, kind: Operation, saved: JsonRecord) -> JsonRecord:
        if "failure" in saved:
            delay = saved.get("retry_after")
            raise ProviderFailure(FailureCode(str(saved["failure"])), operation=kind, provider=str(saved["provider"]),
                                  retry_after=float(delay) if isinstance(delay, (float, int)) else None)
        if "tool_error" in saved:
            error_type = SearchFailure if kind == "search" else ExtractionFailure
            raise error_type(str(saved["tool_error"]))
        return saved


class ReplaySearch:
    def __init__(self, effects: RunEffects, client: SearchProvider):
        self.effects = effects
        self.client = client

    def search(self, query: str) -> list[SearchResult]:
        return self.search_with_timeout(query, timeout_seconds=15)

    def search_with_timeout(self, query: str, *, timeout_seconds: float) -> list[SearchResult]:
        def send() -> JsonRecord:
            bounded = getattr(self.client, "search_with_timeout", None)
            rows = bounded(query, timeout_seconds=timeout_seconds) if bounded else self.client.search(query)
            return {"results": [row.model_dump(mode="json") for row in rows]}

        saved = self.effects.read_tool("search", send)["results"]
        if not isinstance(saved, list):
            raise ValueError("Invalid saved search result")
        return [SearchResult.model_validate(row) for row in saved]


class ReplayExtractor:
    def __init__(self, effects: RunEffects, client: ContentExtractor):
        self.effects = effects
        self.client = client

    def extract(self, result: SearchResult) -> Source:
        return self.extract_with_timeout(result, timeout_seconds=10)

    def extract_with_timeout(self, result: SearchResult, *, timeout_seconds: float) -> Source:
        def send() -> JsonRecord:
            bounded = getattr(self.client, "extract_with_timeout", None)
            source = bounded(result, timeout_seconds=timeout_seconds) if bounded else self.client.extract(result)
            return source.model_dump(mode="json")

        return Source.model_validate(self.effects.read_tool("page", send))

    def extract_many(self, results: list[SearchResult], *,
                     timeout_seconds: float) -> list[Source | ProviderFailure | ExtractionFailure]:
        def reader(result: SearchResult) -> Callable[[], JsonRecord]:
            def send() -> JsonRecord:
                bounded = getattr(self.client, "extract_with_timeout", None)
                source = bounded(result, timeout_seconds=timeout_seconds) if bounded else self.client.extract(result)
                return source.model_dump(mode="json")
            return send

        rows = self.effects.read_pages([reader(result) for result in results])
        return [row if isinstance(row, Exception) else Source.model_validate(row) for row in rows]


class ReplayDocuments:
    def __init__(self, effects: RunEffects, client: DocumentReader):
        self.effects = effects
        self.client = client

    def list_documents(self, owner_id: UUID) -> list[DocumentInfo]:
        # Access can change during a job, so the list is never replayed.
        return self.client.list_documents(owner_id)

    def read_document(self, owner_id: UUID, document_id: str) -> DocumentText:
        return DocumentText.model_validate(self.effects.read_tool(
            "document", lambda: self.client.read_document(owner_id, document_id).model_dump(mode="json"),
        ))


class ReplayModel:
    def __init__(self, effects: RunEffects, client: StructuredModelProvider, provider: str,
                 estimate: Callable[[str, int], Decimal | None]):
        self.effects, self.client, self.provider, self.estimate = effects, client, provider, estimate

    def estimate_cost(self, task: str, output_tokens: int) -> Decimal | None:
        return self.estimate(task, output_tokens)

    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
        return self.generate_limited(task, schema, timeout_seconds=30, output_tokens=1200)

    def generate_limited[Reply: BaseModel](self, task: str, schema: type[Reply], *,
                                          timeout_seconds: float, output_tokens: int) -> tuple[Reply, ModelUsage]:
        self.effects.check_active()
        journal, claim = self.effects.journal, self.effects.claim
        cost = self.estimate(task, output_tokens)
        if cost is None:
            raise ProviderFailure(FailureCode.BUDGET, operation="model", provider=self.provider)
        key = self.effects.key("model")
        saved = journal.reserve(claim, key, cost, provider=self.provider)
        if saved is None:
            def send() -> tuple[Reply, ModelUsage]:
                bounded = getattr(self.client, "generate_limited", None)
                if bounded is None:
                    raw, usage = self.client.generate_structured(task, schema)
                else:
                    raw, usage = bounded(task, schema, timeout_seconds=timeout_seconds, output_tokens=output_tokens)
                return schema.model_validate(raw), ModelUsage.model_validate(usage)

            telemetry = observer()
            try:
                if telemetry.tracer is not None or telemetry.model_sink is not None:
                    reply, usage = observe_model(self.provider, journal.attempt_count(claim), schema, send,
                                                 allowed_model=getattr(self.client, "model_id", None))
                else:
                    reply, usage = send()
            except (ProviderFailure, ValidationError, TimeoutError) as error:
                code = (error.code if isinstance(error, ProviderFailure) else FailureCode.INVALID_REPLY
                        if isinstance(error, ValidationError) else FailureCode.TIMEOUT)
                delay = error.retry_after if isinstance(error, ProviderFailure) else None
                saved = json_record.validate_python({"failure": code.value, "retry_after": delay})
                journal.complete_attempt(claim, key, saved, actual=None)
            else:
                saved = json_record.validate_python({
                    "reply": reply.model_dump(mode="json"), "usage": usage.model_dump(mode="json"),
                })
                journal.complete_attempt(claim, key, saved, actual=usage.cost_usd)
        if "failure" in saved:
            delay = saved.get("retry_after")
            raise ProviderFailure(FailureCode(str(saved["failure"])), operation="model", provider=self.provider,
                                  retry_after=float(delay) if isinstance(delay, (float, int)) else None)
        return schema.model_validate(saved["reply"]), ModelUsage.model_validate(saved["usage"])


class ReplayStore(ResearchStore):
    def __init__(self, effects: RunEffects):
        store = effects.journal.store
        super().__init__(store.sessions, settings=store.settings)
        self.effects = effects

    def save_plan(self, owner_id: UUID, job_id: UUID, plan: ResearchPlan) -> StoredPlan:
        return StoredPlan.model_validate(self.effects.write("plan", lambda repo: repo.save_plan(plan).model_dump(mode="json")))

    def record_search(self, owner_id: UUID, job_id: UUID, plan_id: UUID, query: PlannedQuery,
                      results: list[SearchResult]) -> StoredSearch:
        return StoredSearch.model_validate(self.effects.write(
            "record_search", lambda repo: repo.record_search(plan_id, query, results).model_dump(mode="json"),
        ))

    def _write_without_result(self, name: str, operation: Callable[[ResearchRepository], Any]) -> None:
        def write(repo: ResearchRepository) -> JsonRecord:
            operation(repo)
            return {}

        self.effects.write(name, write)

    def save_evidence(self, owner_id: UUID, job_id: UUID, plan_id: UUID,
                      sources: list[Source], evidence: list[Evidence]) -> None:
        self._write_without_result("evidence", lambda repo: repo.save_evidence(plan_id, sources, evidence))

    def update_evidence(self, owner_id: UUID, job_id: UUID, plan_id: UUID, evidence: list[Evidence]) -> None:
        self._write_without_result("ratings", lambda repo: repo.update_evidence(plan_id, evidence))

    def record_usage(self, owner_id: UUID, job_id: UUID, usage: ModelUsage) -> None:
        self._write_without_result("usage", lambda repo: repo.record_usage(usage))
