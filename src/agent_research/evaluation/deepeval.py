from collections.abc import Callable, Mapping
from typing import Literal

from .results import ScoreResult

JudgeMetric = Literal["task_completion", "answer_relevancy", "faithfulness", "geval"]
JUDGE_METRICS: tuple[JudgeMetric, ...] = ("task_completion", "answer_relevancy", "faithfulness", "geval")
Judge = Callable[[JudgeMetric, str, str, tuple[str, ...]], float]


class DeepEvalAdapter:
    """Keep judge construction and any credentials outside the runner."""

    def __init__(self, *, judge: Judge | None = None):
        self.judge = judge

    @classmethod
    def from_metrics(cls, metrics: Mapping[JudgeMetric, object]) -> "DeepEvalAdapter":
        try:
            from deepeval.test_case import LLMTestCase  # type: ignore[import-not-found]
        except ImportError:
            return cls()

        def judge(name, question, answer, context):
            metric = metrics.get(name)
            if metric is None:
                raise LookupError("judge_metric_unavailable")
            case = LLMTestCase(input=question, actual_output=answer, retrieval_context=list(context))
            return metric.measure(case)  # type: ignore[missing-attribute]

        return cls(judge=judge)

    def measure(self, metric: JudgeMetric, question: str, answer: str, context: tuple[str, ...]) -> ScoreResult:
        if self.judge is None:
            return ScoreResult(status="unavailable", reason="judge_unavailable")
        try:
            score = self.judge(metric, question, answer, context)
            return ScoreResult(status="measured", score=score)
        except LookupError:
            return ScoreResult(status="unavailable", reason="judge_metric_unavailable")
        except Exception:
            return ScoreResult(status="error", reason="judge_failed")
