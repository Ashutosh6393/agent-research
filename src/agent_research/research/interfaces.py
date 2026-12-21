"""Contracts for outside services and research checks."""

from decimal import Decimal
from typing import Protocol

from pydantic import Field

from .schemas import ModelUsage, ResearchReport, ResearchRequest, SearchResult, Source
from .schemas.common import NonBlank, ResearchData


class ModelProvider(Protocol):
    def generate(self, task: str) -> tuple[str, ModelUsage]: ...


class SearchProvider(Protocol):
    def search(self, query: str) -> list[SearchResult]: ...


class ContentExtractor(Protocol):
    def extract(self, result: SearchResult) -> Source: ...


class BudgetManager(Protocol):
    def allows(self, amount: Decimal) -> bool: ...
    def record(self, usage: ModelUsage) -> None: ...


class EvaluationResult(ResearchData):
    passed: bool
    notes: list[NonBlank] = Field(default_factory=list)


class Evaluator(Protocol):
    def evaluate(self, request: ResearchRequest, report: ResearchReport) -> EvaluationResult: ...
