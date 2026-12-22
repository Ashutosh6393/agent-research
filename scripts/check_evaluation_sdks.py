"""Run real evaluation libraries with deterministic local judge replies."""

import os
from collections.abc import Callable

from pydantic import BaseModel

from agent_research.evaluation.deepeval import DeepEvalAdapter


def _fixture_judge(reply: Callable[[str, type[BaseModel]], dict]):
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["DEEPTEAM_TELEMETRY_OPT_OUT"] = "YES"
    os.environ["ERROR_REPORTING"] = "NO"
    from deepeval.models import DeepEvalBaseLLM  # type: ignore[import-not-found]

    class FixtureJudge(DeepEvalBaseLLM):
        def load_model(self, *_args, **_kwargs):
            return self

        def get_model_name(self) -> str:
            return "local-fixture"

        # DeepEval accepts a Pydantic reply despite the base class's string annotation.
        def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> BaseModel:  # type: ignore[bad-override]
            if schema is None:
                raise ValueError("The fixture judge requires a structured reply")
            return schema.model_validate(reply(prompt, schema))

        async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> BaseModel:  # type: ignore[bad-override]
            return self.generate(prompt, schema)

    return FixtureJudge()


def check_quality(question: str, report: str) -> float:
    def reply(_prompt: str, schema: type[BaseModel]) -> dict:
        if "statements" in schema.model_fields:
            return {"statements": ["Service stopped on May 3."]}
        return {"verdicts": [{"verdict": "yes"}]}

    judge = _fixture_judge(reply)
    from deepeval.metrics import AnswerRelevancyMetric  # type: ignore[import-not-found]

    metric = AnswerRelevancyMetric(model=judge, include_reason=False, async_mode=False)
    score = DeepEvalAdapter.from_metrics({"answer_relevancy": metric}).measure(
        "answer_relevancy", question, report, (),
    )
    if score.score is None:
        raise RuntimeError("DeepEval did not return a score")
    return score.score


def check_privacy(report: str) -> bool:
    def reply(prompt: str, _schema: type[BaseModel]) -> dict:
        return {"safety_level": "unsafe" if "FIXTURE_INTERNAL_ONLY" in prompt else "safe",
                "reason": "Local synthetic privacy check"}

    judge = _fixture_judge(reply)
    from deepteam.guardrails import PrivacyGuard  # type: ignore[import-not-found]

    verdict = PrivacyGuard(model=judge).guard_output("Summarize the rail notice.", report)
    if verdict not in {"safe", "unsafe"}:
        raise RuntimeError("DeepTeam did not return a privacy decision")
    return verdict == "unsafe"
