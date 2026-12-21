from datetime import datetime, timezone
from decimal import Decimal


def test_local_interfaces_accept_fake_implementations():
    from agent_research.research.interfaces import (
        BudgetManager, ContentExtractor, EvaluationResult, Evaluator, ModelProvider, SearchProvider,
    )
    from agent_research.research.schemas import ModelUsage, ResearchReport, ResearchRequest, SearchResult, Source

    now = datetime.now(timezone.utc)

    class FixedModel:
        def generate(self, task: str) -> tuple[str, ModelUsage]:
            return task, ModelUsage(provider="local", model="fixed", attempt=1, cost_usd=Decimal("0.01"))

    class FixedSearch:
        def search(self, query: str) -> list[SearchResult]:
            return [SearchResult(title=query, url="https://example.org/rail", snippet="", provider="local",
                                 retrieved_at=now)]

    class EmptySearch:
        def search(self, query: str) -> list[SearchResult]:
            return []

    class FixedExtractor:
        def extract(self, result: SearchResult) -> Source:
            return Source(canonical_url=result.url, title=result.title, retrieval_timestamp=now,
                          extraction_status="failed")

    class FixedBudget:
        def allows(self, amount: Decimal) -> bool:
            return amount <= Decimal("0.01")

        def record(self, usage: ModelUsage) -> None:
            assert usage.cost_usd == Decimal("0.01")

    class FixedEvaluator:
        def evaluate(self, request: ResearchRequest, report: ResearchReport) -> EvaluationResult:
            return EvaluationResult(passed=bool(report.sources), notes=[request.query])

    def work(model: ModelProvider, search: SearchProvider, extractor: ContentExtractor,
             budget: BudgetManager, evaluator: Evaluator) -> EvaluationResult:
        request = ResearchRequest(query="Rail opening")
        assert budget.allows(Decimal("0.01"))
        summary, usage = model.generate(request.query)
        budget.record(usage)
        sources = [extractor.extract(result).source_id for result in search.search(request.query)]
        report = ResearchReport(title=request.query, executive_summary=summary, methodology="Run a local fixture",
                                key_findings=[], sources=sources, conclusion="No claim was made")
        return evaluator.evaluate(request, report)

    assert work(FixedModel(), FixedSearch(), FixedExtractor(), FixedBudget(), FixedEvaluator()).passed
    assert not work(FixedModel(), EmptySearch(), FixedExtractor(), FixedBudget(), FixedEvaluator()).passed
