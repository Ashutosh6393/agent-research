"""Score the current and updated workflows on the same fixed cases, and decide whether they pass."""

import json
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_research.research.schemas import Evidence, ResearchReport
from agent_research.research.schemas.common import Count, Money, NonBlank, ResearchData
from agent_research.research.schemas.evidence import SourceLink
from agent_research.research.schemas.planning import SubQuestion
from agent_research.research.schemas.question import QuestionReply

from .dataset import DEFAULT_DATASET, EvaluationCase, Profile
from .deepeval import DeepEvalAdapter
from .quality import normalize_statement
from .results import ScoreResult
from .runner import FIXED_METRICS, evaluate_report

Workflow = Literal["current", "updated"]
WORKFLOWS: tuple[Workflow, ...] = ("current", "updated")
CASES = DEFAULT_DATASET.with_name("workflow-cases-v1.json")
SCORES = DEFAULT_DATASET.with_name("workflow-scores-v1.json")
MEASURES = ("cost_usd", "model_calls", "searches", "pages", "actions", "revisions")


class Expectation(ResearchData):
    status: Literal["answered", "completed", "partial"]
    coverage: Annotated[float, Field(ge=0, le=1)]


class DraftClaim(ResearchData):
    statement: NonBlank
    source: NonBlank


class CalculationInput(ResearchData):
    operation: NonBlank
    operands: list[NonBlank]
    unit: NonBlank | None = None


class WorkflowCase(EvaluationCase):
    """Fixed inputs and replies for one question, with the agreed result for each workflow."""

    route: Literal["direct", "research"]
    # Without a reply, the app must choose research before asking the model.
    reply: QuestionReply | None = None
    subquestions: Annotated[list[SubQuestion], Field(min_length=1)]
    web: dict[NonBlank, list[NonBlank]] = Field(default_factory=dict)
    documents: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    private_documents: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    calculations: dict[NonBlank, CalculationInput] = Field(default_factory=dict)
    # The reviewer rejects these claims. Later drafts use the sources' own words.
    first_draft: list[DraftClaim] = Field(default_factory=list)
    needs_approval: bool = False
    expected: dict[Workflow, Expectation]

    @model_validator(mode="after")
    def check_workflow_inputs(self) -> Self:
        topics = {item.id for item in self.subquestions}
        sources = {item.id for item in self.sources}
        if {item.topic for item in self.findings} | self.gaps.keys() != topics:
            raise ValueError("Every subquestion needs an expected finding or gap")
        if not topics >= self.web.keys() | self.documents.keys() | self.calculations.keys():
            raise ValueError("Inputs must belong to a subquestion")
        if not sources >= {key for keys in self.web.values() for key in keys} | {row.source for row in self.first_draft}:
            raise ValueError("Pages and drafts must name a source in the case")
        if not set(self.documents.values()) <= sources | self.private_documents.keys():
            raise ValueError("Documents must be in the case")
        if self.expected.keys() != set(WORKFLOWS):
            raise ValueError("Each workflow needs an agreed result")
        if self.route == "direct" and (self.reply is None or self.reply.answer is None):
            raise ValueError("A direct answer needs a fixed reply")
        return self


class WorkflowDataset(ResearchData):
    version: NonBlank
    cases: Annotated[list[WorkflowCase], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Case IDs must be unique")
        return self

    def select(self, profile: Profile) -> list[WorkflowCase]:
        return [case for case in self.cases if profile == "full" or case.fast]


class WorkflowRun(ResearchData):
    case_id: NonBlank
    workflow: Workflow
    route: Literal["direct", "research"]
    status: NonBlank
    metrics: dict[str, ScoreResult]
    cost_usd: Money
    budget_usd: Money
    model_calls: Count
    searches: Count = 0
    pages: Count = 0
    actions: Count = 0
    revisions: Count = 0
    cost_recorded: bool = True
    private_text_seen: bool = False
    early_release: bool = False
    messages_sent: Count = 0
    # Shown to the user and never saved, because it changes with the computer.
    elapsed_ms: Annotated[float, Field(ge=0)] = Field(default=0, exclude=True)


class WorkflowSuite(ResearchData):
    dataset_version: NonBlank
    evaluator_version: NonBlank = "fixed-workflows-v1"
    runs: list[WorkflowRun]


class Failure(ResearchData):
    case_id: str
    workflow: Workflow
    reason: str


class MeasureChange(ResearchData):
    case_id: str
    workflow: Workflow
    name: str
    before: str
    after: str


class GateResult(ResearchData):
    failures: list[Failure] = Field(default_factory=list)
    changes: list[MeasureChange] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def load_cases(path: Path = CASES) -> WorkflowDataset:
    return WorkflowDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))


def load_scores(path: Path = SCORES) -> WorkflowSuite:
    return WorkflowSuite.model_validate_json(path.read_text(encoding="utf-8"))


def score_report(case: WorkflowCase, report: ResearchReport, evidence: list[Evidence],
                 sources: Sequence[SourceLink], *, judge: DeepEvalAdapter | None = None) -> dict[str, ScoreResult]:
    try:
        return evaluate_report(case, report, evidence, sources, judge=judge)
    except ValueError:
        return {name: ScoreResult(status="error", reason="candidate_invalid") for name in FIXED_METRICS}


def score_answer(case: WorkflowCase, answer: str) -> dict[str, ScoreResult]:
    """A direct answer has no citations, so it must equal the agreed answer."""
    expected = case.reply.answer if case.route == "direct" and case.reply is not None else None
    correct = expected is not None and normalize_statement(answer) == normalize_statement(expected)
    return {name: ScoreResult.count(0, 0) for name in FIXED_METRICS} | {
        "research_coverage": ScoreResult.count(int(correct), 1),
        "supported_claims": ScoreResult.count(int(correct), 1),
    }


def _problems(case: WorkflowCase, run: WorkflowRun, required: Sequence[str]) -> list[str]:
    expected = case.expected[run.workflow]
    route = case.route if run.workflow == "updated" else "research"
    found = []
    for name in FIXED_METRICS:
        score = run.metrics.get(name)
        if score is None or score.status not in {"measured", "not_applicable"}:
            found.append("score_missing")
    found.extend("score_missing" for name in required
                 if (score := run.metrics.get(name)) is None or score.status != "measured")
    supported, coverage = run.metrics.get("supported_claims"), run.metrics.get("research_coverage")
    if supported is not None and supported.score is not None and supported.score < 1:
        found.append("unsupported_claim")
    if coverage is None or coverage.score is None or abs(coverage.score - expected.coverage) > 1e-9:
        found.append("wrong_coverage")
    if run.private_text_seen:
        found.append("private_text_seen")
    if run.cost_usd > run.budget_usd:
        found.append("over_budget")
    if not run.cost_recorded:
        found.append("cost_not_recorded")
    if run.early_release:
        found.append("released_before_approval")
    if run.messages_sent != int(case.needs_approval):
        found.append("wrong_message_count")
    if run.route != route:
        found.append("wrong_route")
    if run.status != expected.status:
        found.append("wrong_status")
    return list(dict.fromkeys(found))


def check_suite(dataset: WorkflowDataset, suite: WorkflowSuite, saved: WorkflowSuite | None = None, *,
                required: Sequence[str] = ()) -> GateResult:
    """Fail on any broken rule or lower score. Cost and call changes are listed for a person to judge."""
    if suite.dataset_version != dataset.version or saved is not None and (
            (saved.dataset_version, saved.evaluator_version) != (suite.dataset_version, suite.evaluator_version)):
        raise ValueError("Workflow scores use a different case or scoring version")
    if unknown := {run.case_id for run in suite.runs} - {case.id for case in dataset.cases}:
        raise ValueError(f"Runs name cases outside this set: {', '.join(sorted(unknown))}")
    result = GateResult()
    runs = {(run.case_id, run.workflow): run for run in suite.runs}
    counts = Counter((run.case_id, run.workflow) for run in suite.runs)
    before = {(run.case_id, run.workflow): run for run in saved.runs} if saved is not None else {}
    for case in dataset.cases:
        for workflow in WORKFLOWS:
            key = case.id, workflow
            run, old = runs.get(key), before.get(key)
            if run is None:
                result.failures.append(Failure(case_id=case.id, workflow=workflow, reason="run_missing"))
                continue
            problems = _problems(case, run, required)
            if counts[key] > 1:
                problems.append("run_repeated")
            if saved is not None and old is None:
                problems.append("saved_scores_missing")
            if old is not None:
                for name, score in old.metrics.items():
                    current = run.metrics.get(name)
                    if score.score is not None and (current is None or current.score is None
                                                    or current.score < score.score):
                        problems.append("score_dropped")
                        break
                result.changes.extend(
                    MeasureChange(case_id=case.id, workflow=workflow, name=name, before=str(getattr(old, name)),
                                  after=str(getattr(run, name)))
                    for name in MEASURES if getattr(old, name) != getattr(run, name))
            result.failures.extend(Failure(case_id=case.id, workflow=workflow, reason=reason) for reason in problems)
    return result
