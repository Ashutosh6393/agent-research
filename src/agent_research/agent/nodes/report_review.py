"""Turn a report check into a revision, more research, or a final report."""

import logging
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID

from agent_research.agent.state import JsonRecord, ResearchState
from agent_research.research.schemas import Evidence, ResearchClaim, ResearchReport

from .actions import MAX_TURNS, evidence_links
from .quality import normalized
from .quality_steps import QualitySteps
from .reporting import ReportDraft

logger = logging.getLogger(__name__)

MAX_REVISIONS = 2
MAX_FINDINGS = 25


def _claim_key(statement: str, evidence_ids: Sequence[UUID | str]) -> list[str]:
    return [normalized(statement), *sorted(str(key) for key in evidence_ids)]


class ReportReview:
    """All progress lives in the graph state, so a restarted worker continues the same loop."""

    def __init__(self, quality: QualitySteps):
        self.quality = quality
        # Corrections come first, so the reading list waits for the final report.
        quality.reading_later = True
        self.calls = quality.calls
        self.retrieval = quality.retrieval

    def synthesize(self, state: ResearchState) -> dict:
        checked = state.get("checked_report")
        if (checked is not None and not state.get("rejected_findings")
                and evidence_links(state["evidence"]) == state.get("checked_links")):
            return {"draft_ready": False}
        output = self.quality.synthesize(state)
        if "draft" not in output:
            return {**output, "draft_ready": False, "rejected_findings": []}
        approved = ResearchReport.model_validate(checked["report"]).key_findings if checked else []
        # The same words on the same evidence were already checked.
        seen = [*state.get("refused_claims", []), *(_claim_key(row.statement, row.evidence_ids) for row in approved)]
        added: list[ResearchClaim] = []
        for claim in ReportDraft.model_validate(output["draft"]).findings:
            key = _claim_key(claim.statement, claim.evidence_ids)
            if checked is None or key not in seen:
                added.append(claim)
        draft = ReportDraft(findings=[*approved, *added][:MAX_FINDINGS])
        return {**output, "draft": draft.model_dump(mode="json"),
                "draft_from_excerpt": output.get("draft_from_excerpt", False),
                "draft_ready": checked is None or bool(added), "rejected_findings": []}

    def verify(self, state: ResearchState) -> dict:
        checked = state.get("checked_report")
        rejected: list[JsonRecord] = []
        refused = state.get("refused_claims", [])
        issues = state["issues"]
        reviewed = True
        if checked is None or state.get("draft_ready", True):
            output = self.quality.verify(state)
            rejected = output.pop("rejected_findings")
            refused = [*refused, *(_claim_key(str(row["statement"]), cast(list[str], row["evidence_ids"])) for row in rejected)]
            reviewed = "claim_review_unavailable" not in output["issues"]
            current: dict[str, Any] = {**{key: output[key] for key in ("report", "coverage", "unsupported_findings")},
                       "draft": state.get("draft", {"findings": []}),
                       "notes": [item for item in output["issues"] if item not in state["issues"]]}
            if checked is None or (reviewed and self._rank(state, current) >= self._rank(state, checked)):
                checked = current
                issues = output["issues"]
            else:
                issues = [*issues, *checked["notes"]]
        else:
            issues = [*issues, *checked["notes"]]

        links = evidence_links(state["evidence"])
        unanswered = self._unanswered(state, checked)
        step = self._next(state, checked, rejected, unanswered, links) if reviewed else "finish"
        logger.info("report_review execution=%s next=%s approved=%d rejected=%d unanswered=%d",
                    state["execution_id"], step, len(checked["report"]["key_findings"]), len(rejected), len(unanswered))
        output = {
            "report": checked["report"], "coverage": checked["coverage"], "draft": checked["draft"],
            "unsupported_findings": checked["unsupported_findings"], "issues": issues, "next_step": step,
            "checked_report": checked, "checked_links": links, "refused_claims": refused, "draft_ready": False,
            "rejected_findings": rejected if step == "revise" else [],
        }
        if step == "finish":
            reading = self.quality.reading_list(state)
            if reading:
                output["report"] = {**checked["report"], "reading": [row.model_dump(mode="json") for row in reading]}
            return output
        # Problems with this draft matter only if it becomes the final report.
        output["issues"] = state["issues"]
        if step == "revise":
            return {**output, "revisions": state.get("revisions", 0) + 1}
        return {**output, "returned_links": links, "coverage": [
            {**row, "status": "missing"} if row["subquestion_id"] in unanswered else row for row in checked["coverage"]]}

    def _next(self, state: ResearchState, checked: dict, rejected: list[JsonRecord], unanswered: set[str],
              links: int) -> str:
        writer, reviewer, final = self.calls.model, self.quality.reviewer, self.quality.final_reviewer
        task = self.calls.synthesis_task({**state, "checked_report": checked, "rejected_findings": rejected})
        if (rejected and state.get("revisions", 0) < MAX_REVISIONS
                and self.calls.can_reserve([(writer, task), (final, task)])):
            return "revise"
        if (unanswered and links != state.get("returned_links") and len(state.get("actions", [])) < MAX_TURNS
                and state.get("reviews", 0) < self.calls.request.max_iterations
                # One choice, then the review, draft, and final check that must follow it.
                and self.calls.can_reserve([(writer, task), (reviewer, task), (writer, task), (final, task)])):
            return "act"
        return "finish"

    def _answered(self, state: ResearchState, checked: dict) -> set[str]:
        evidence = {item.evidence_id: item for item in map(Evidence.model_validate, state["evidence"])}
        return {question for claim in ResearchReport.model_validate(checked["report"]).key_findings
                for key in claim.evidence_ids for question in evidence[key].associated_subquestion_ids}

    def _unanswered(self, state: ResearchState, checked: dict) -> set[str]:
        # A disagreement is a result of its own. Asking again would not settle it.
        disputed = {row["subquestion_id"] for row in checked["report"]["disagreements"]}
        questions = {str(row["id"]) for row in state["plan"]["sub_questions"]}  # type: ignore[index]
        return questions - disputed - self._answered(state, checked)

    def _rank(self, state: ResearchState, checked: dict) -> tuple[int, int]:
        return len(self._answered(state, checked)), len(checked["report"]["key_findings"])
