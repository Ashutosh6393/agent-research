"""Contracts for outside services and research checks."""

from decimal import Decimal
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from .schemas import ModelUsage, ResearchReport, ResearchRequest, SearchResult, Source
from .schemas.common import NonBlank, ResearchData
from .schemas.documents import DocumentInfo, DocumentText


class ModelProvider(Protocol):
    def generate(self, task: str) -> tuple[str, ModelUsage]: ...


class StructuredModelProvider(Protocol):
    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]: ...


class SearchProvider(Protocol):
    def search(self, query: str) -> list[SearchResult]: ...


class ContentExtractor(Protocol):
    def extract(self, result: SearchResult) -> Source: ...


class DocumentReader(Protocol):
    """Raise ToolDenied for a blocked read and ExtractionFailure for a failed one."""

    def list_documents(self, owner_id: UUID) -> list[DocumentInfo]: ...
    def read_document(self, owner_id: UUID, document_id: str) -> DocumentText: ...


class BudgetManager(Protocol):
    def allows(self, amount: Decimal) -> bool: ...
    def record(self, usage: ModelUsage) -> None: ...


class EvaluationResult(ResearchData):
    passed: bool
    notes: list[NonBlank] = Field(default_factory=list)


class Evaluator(Protocol):
    def evaluate(self, request: ResearchRequest, report: ResearchReport) -> EvaluationResult: ...
