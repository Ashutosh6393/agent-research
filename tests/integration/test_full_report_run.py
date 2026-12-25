"""Run a job whose writer returns a full report, and read it back."""

import json

from agent_research.agent.state import RunLimits
from agent_research.llm.router import ModelRoute, ModelRouter
from agent_research.research.schemas.usage import ModelUsage
from agent_research.research.services.run import run_research
from decimal import Decimal
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]
from test_time_for_report import SlowWorld


class FullReport(SlowWorld):
    """Give each finding a part, and note how much room each call had."""

    def __init__(self):
        super().__init__(pages=2, page_seconds=0, model_seconds=0)
        self.room = {}

    def generate_structured(self, task, schema):
        return self.generate_limited(task, schema, timeout_seconds=0, output_tokens=0)

    def generate_limited(self, task, schema, *, timeout_seconds, output_tokens):
        self.room[schema.__name__] = (timeout_seconds, output_tokens)
        data, usage = self.fixed.invoke_structured(task, schema)
        if schema.__name__ == "ReportDraft":
            question = next(iter(json.loads(task)["subquestions"]))
            first = data["findings"][0]
            data = {"findings": [{**first, "part": "answer"},
                                 {**first, "part": "detail", "subquestion_id": question},
                                 {**first, "part": "conclusion"}]}
        return schema.model_validate(data), ModelUsage.model_validate(usage)


def test_full_report_is_saved_with_its_sections(owned_store):
    _, store, owner, job = owned_store
    world = FullReport()
    router = ModelRouter(primary=ModelRoute("primary", world, lambda task, tokens: Decimal("0.01")))
    result = run_research(owner, job, store=store, model=world, router=router, search=world, extractor=world,
                          quality_review=world, clock=lambda: world.now, limits=RunLimits())
    assert result.report is not None, result.issues
    saved = store.read_report(owner, job, result.report.version)
    assert saved.format_version == 3 and saved.data.sections[0].heading
    assert [row.part for row in saved.data.key_findings] == ["answer", "detail", "conclusion"]
    assert saved.data.conclusion == saved.data.key_findings[-1].statement
    seconds, tokens = world.room["ReportDraft"]
    assert 30 < seconds <= 60 and tokens == 3600
    assert world.room["ClaimReviews"] == (30, 1200)
