import re
from collections.abc import Iterable
from uuid import UUID

from pydantic import ConfigDict, Field, field_validator

from agent_research.guardrails.text import PAGE_INSTRUCTION
from agent_research.research.schemas import Evidence, ResearchClaim, ResearchReport
from agent_research.research.schemas.evidence import ReportSection
from agent_research.research.schemas.common import NonBlank, ResearchData, retain_valid_model_rows

MODEL_LINK = re.compile(r"(?i)\b(?:https?://|www\.)|\]\s*[\[(]|<[^>]+>")


class ReportDraft(ResearchData):
    findings: list[ResearchClaim] = Field(max_length=25)

    @field_validator("findings", mode="before")
    @classmethod
    def keep_valid_findings(cls, value: object) -> object:
        if isinstance(value, list) and len(value) > 25:
            return value
        return retain_valid_model_rows(value, ResearchClaim)


ENGLISH_WORDS = frozenset("the of and to is are does do what when how why which with for about that this it from by".split())


def is_english(text: str) -> bool:
    """Say whether Latin text reads as English, by its common words."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return bool(words) and sum(word in ENGLISH_WORDS for word in words) / len(words) >= 0.08


class ReadingNote(ResearchData):
    # Models often add a title or link here. Only these two fields are used.
    model_config = ConfigDict(extra="ignore")
    source: int
    summary: NonBlank


class ReadingList(ResearchData):
    items: list[ReadingNote] = Field(max_length=25)

    @field_validator("items", mode="before")
    @classmethod
    def keep_valid_items(cls, value: object) -> object:
        return retain_valid_model_rows(value, ReadingNote)


def repair_ids(draft: ReportDraft, known: Iterable[UUID]) -> ReportDraft:
    """Fix an evidence ID the model copied with a few wrong characters. The finding is still checked afterwards."""
    ids = {str(key): key for key in known}

    def repaired(key: UUID) -> UUID:
        if str(key) in ids:
            return key
        close = [saved for text, saved in ids.items() if sum(a != b for a, b in zip(str(key), text)) <= 4]
        return close[0] if len(close) == 1 else key

    return ReportDraft(findings=[
        row.model_copy(update={"evidence_ids": list(dict.fromkeys(map(repaired, row.evidence_ids)))})
        for row in draft.findings])


def verify_draft(title: str, questions: dict[str, str], evidence: list[Evidence],
                 draft: ReportDraft) -> tuple[ResearchReport, list[str]]:
    known = {item.evidence_id: item for item in evidence}
    findings = []
    sources: dict[UUID, None] = {}
    coverage: set[str] = set()
    issues = []
    limitations = []
    for finding in draft.findings:
        if any(key not in known for key in finding.evidence_ids):
            if "invalid_citation" not in issues:
                issues.append("invalid_citation")
                limitations.append("A finding was removed because its citation was unavailable.")
            continue
        link_free_notes = [note for note in finding.limitations if not MODEL_LINK.search(note)]
        unsafe_statement = MODEL_LINK.search(finding.statement)
        if unsafe_statement or len(link_free_notes) != len(finding.limitations):
            if "model_written_link" not in issues:
                issues.append("model_written_link")
                limitations.append("A link supplied by the model was removed.")
        safe_notes = [note for note in link_free_notes if not PAGE_INSTRUCTION.search(note)]
        instruction_statement = PAGE_INSTRUCTION.search(finding.statement)
        if instruction_statement or len(safe_notes) != len(link_free_notes):
            if "page_instruction_removed" not in issues:
                issues.append("page_instruction_removed")
                limitations.append("An instruction from source text was removed.")
        if unsafe_statement or instruction_statement:
            continue
        known_question = finding.subquestion_id if finding.subquestion_id in questions else None
        findings.append(finding.model_copy(update={"limitations": safe_notes, "subquestion_id": known_question}))
        for key in finding.evidence_ids:
            item = known[key]
            sources[item.source_id] = None
            coverage.update(item.associated_subquestion_ids)
    missing = [question for key, question in questions.items() if key not in coverage]
    if missing:
        issues.append("missing_coverage")
        limitations.extend(f"Evidence did not establish an answer to: {question}" for question in missing)
    answers = [item.statement for item in findings if item.part == "answer"]
    conclusions = [item.statement for item in findings if item.part == "conclusion"]
    in_section = {item.subquestion_id for item in findings if item.part not in {"answer", "conclusion"}}
    return ResearchReport(
        title=title,
        executive_summary=" ".join(answers or [item.statement for item in findings]) or "No findings could be verified.",
        methodology="Planned one research round, searched for sources, and checked evidence links.",
        key_findings=findings, limitations=limitations, sources=list(sources),
        conclusion=" ".join(conclusions) or (
            "See the cited findings and research limits." if findings else "More evidence is needed."),
        sections=[ReportSection(subquestion_id=key, heading=question) for key, question in questions.items()
                  if key in in_section],
    ), issues
