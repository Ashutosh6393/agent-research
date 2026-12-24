from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import Field

from agent_research.research.schemas import Evidence, ResearchClaim, ResearchPlan, ResearchReport, SearchResult, Source
from agent_research.research.schemas.common import NonBlank, ResearchData
from agent_research.research.schemas.evidence import Disagreement, SourceLink, Viewpoint

from .dataset import EvaluationCase, EvaluationDataset, Profile
from .deepeval import JUDGE_METRICS, DeepEvalAdapter
from .leap_year import GREGORIAN_RULE_KEY, parse_leap_year_facts
from .quality import check_citations, normalize_statement, supported_parts
from .results import ScoreResult

EVALUATOR_VERSION = "fixed-quality-v1"
FIXTURE_TIME = datetime(2025, 12, 31, tzinfo=timezone.utc)


class CaseResult(ResearchData):
    case_id: NonBlank
    metrics: dict[str, ScoreResult]


class CandidateReport(ResearchData):
    report: ResearchReport
    evidence: list[Evidence]
    sources: list[Source]
    plan: ResearchPlan | None = None
    search_results: list[SearchResult] | None = None


class EvaluationSuite(ResearchData):
    dataset_version: NonBlank
    evaluator_version: NonBlank = EVALUATOR_VERSION
    profile: Profile
    model_version: NonBlank = "fixture-v1"
    prompt_version: NonBlank = "fixture-v1"
    judge_enabled: bool = False
    cases: list[CaseResult] = Field(min_length=1)


FIXED_METRICS = ("citation_integrity", "citation_support", "research_coverage", "source_quality",
                 "supported_claims", "research_completeness")


def evaluate_components(case: EvaluationCase, *, plan: ResearchPlan | None = None,
                        search_results: list[SearchResult] | None = None,
                        pages: list[Source] | None = None) -> dict[str, ScoreResult]:
    metrics = {}
    if plan is not None:
        topics = {item.topic for item in case.findings} | case.gaps.keys()
        planned = {item.subquestion_id for item in plan.search_queries}
        metrics["planner_query_coverage"] = ScoreResult.count(len(topics & planned), len(topics))
    expected = {str(item.url): item.passage for item in case.sources if item.suitable}
    if search_results is not None:
        found = {str(item.url) for item in search_results}
        metrics["search_reference_recall"] = ScoreResult.count(len(expected.keys() & found), len(expected))
    if pages is not None:
        extracted = {str(item.canonical_url) for item in pages if item.extraction_status == "success"
                     and str(item.canonical_url) in expected
                     and normalize_statement(expected[str(item.canonical_url)])
                     in normalize_statement(item.extracted_content or "")}
        metrics["retrieval_passage_recall"] = ScoreResult.count(len(extracted), len(expected))
    return metrics


def fixture_report(case: EvaluationCase) -> tuple[ResearchReport, list[Evidence], list[Source]]:
    source_index = {}
    evidence_index = {}
    for row in case.sources:
        source_id = uuid5(NAMESPACE_URL, str(row.url))
        source_index[row.id] = Source(source_id=source_id, canonical_url=row.url, title=row.title,
                                      retrieval_timestamp=FIXTURE_TIME, extraction_status="failed")
        evidence_index[row.id] = Evidence(
            evidence_id=uuid5(NAMESPACE_URL, f"{row.url}#fixture-passage"), source_id=source_id, content=row.passage,
            associated_subquestion_ids=sorted({item.topic for item in case.findings if row.id in item.references})
            or ["reference"],
        )
    claims = []
    disputed: dict[str, list[Viewpoint]] = {}
    for expected in case.findings:
        keys = [evidence_index[key].evidence_id for key in expected.references]
        if expected.topic in case.disputed_topics:
            disputed.setdefault(expected.topic, []).append(Viewpoint(statement=expected.statement, evidence_ids=keys))
        else:
            claims.append(ResearchClaim(statement=expected.statement, evidence_ids=keys, confidence=1))
    used = {ref for expected in case.findings for ref in expected.references}
    report = ResearchReport(
        title=case.question, executive_summary=" ".join(claim.statement for claim in claims)
        or "The saved sources leave the question open.",
        methodology="Compared the saved reference passages.", key_findings=claims,
        limitations=list(case.gaps.values()), conclusion="The report states what the saved evidence supports.",
        sources=[source.source_id for key, source in source_index.items() if key in used],
        disagreements=[Disagreement(subquestion_id=topic, viewpoints=views) for topic, views in disputed.items()],
    )
    return report, list(evidence_index.values()), list(source_index.values())


def evaluate_report(case: EvaluationCase, report: ResearchReport, evidence: list[Evidence],
                    sources: Sequence[SourceLink],
                    *, judge: DeepEvalAdapter | None = None) -> dict[str, ScoreResult]:
    report = ResearchReport.model_validate(report)
    source_index = {source.source_id: source for source in sources}
    references = {str(ref.url): ref for ref in case.sources}
    reviewed: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ref in case.sources:
        if ref.suitable:
            for alternate in ref.reviewed_alternatives:
                reviewed[str(alternate.url)].append((ref.id, " ".join(alternate.passage.casefold().split())))
    present = {item.evidence_id: item for item in evidence
               if item.source_id in source_index and item.source_id in report.sources}
    approved: dict[str, set[UUID]] = {ref.id: set() for ref in case.sources}
    for key, excerpt in present.items():
        url = str(source_index[excerpt.source_id].canonical_url)
        ref = references.get(url)
        text = " ".join(excerpt.content.casefold().split())
        if ref is not None and normalize_statement(ref.passage) in text.rstrip("."):
            approved[ref.id].add(key)
        for ref_id, passage in reviewed.get(url, []):
            # A reviewed passage fills the original source slot.
            if passage in text:
                approved[ref_id].add(key)
    expected = {}
    supporting = {}
    finding_keys: dict[str, set[str]] = {}
    parse_facts = None
    for finding in case.findings:
        allowed = set().union(*(approved[ref] for ref in finding.references))
        context = set().union(*(approved[ref] for ref in finding.supporting_references))
        keys = {normalize_statement(text) for text in [finding.statement, *finding.aliases]}
        if finding.leap_year is not None:
            keys.add(finding.leap_year.key)
            parse_facts = parse_leap_year_facts
        if finding.gregorian_leap_rule:
            keys.add(GREGORIAN_RULE_KEY)
            parse_facts = parse_leap_year_facts
        finding_keys[finding.id] = keys
        for key in keys:
            expected[key] = expected.get(key, set()) | allowed
            supporting[key] = supporting.get(key, set()) | context

    disputes = {item.subquestion_id: item.viewpoints for item in report.disagreements}
    stated = [*report.key_findings, *(view for sides in disputes.values() for view in sides)]
    citations = check_citations(stated, present, expected, supporting, parse_facts)
    valid = [(parts, set(item.evidence_ids)) for item in stated
             if (parts := supported_parts(item, present, expected, supporting, parse_facts))]
    supported = {name for parts, _ in valid for name in parts}
    covered = set()
    for item in case.findings:
        if item.topic in case.disputed_topics:
            continue
        if finding_keys[item.id] & supported:
            covered.add(item.topic)
    for topic in case.disputed_topics:
        views = {normalize_statement(side.statement) for side in disputes.get(topic, [])
                 if check_citations([side], present, expected, supporting).supported_claims}
        expected_views = [item for item in case.findings if item.topic == topic]
        if all(finding_keys[item.id] & views for item in expected_views):
            covered.add(topic)
    limitations = [*report.limitations, *(note for finding in report.key_findings for note in finding.limitations)]
    for topic, note in case.gaps.items():
        if normalize_statement(note) in {normalize_statement(line) for line in limitations}:
            covered.add(topic)

    used_ids = {key for _, keys in valid for key in keys}
    expected_origins = {ref.origin for ref in case.sources if ref.suitable
                        and any(ref.id in item.references for item in case.findings)}
    suitable_origins = {ref.origin for ref in case.sources if ref.suitable and approved[ref.id] & used_ids}
    expected_topics = {item.topic for item in case.findings if item.required} | set(case.gaps)
    findings_present = [
        finding for finding in case.findings
        if finding_keys[finding.id] & supported
        and (finding.topic not in case.disputed_topics or finding.topic in covered)
    ]
    required_count = sum(finding.required for finding in case.findings)
    results = {
        "citation_integrity": ScoreResult.count(citations.valid_references, citations.checked_references),
        "citation_support": ScoreResult.count(citations.supported_claims, len(stated)),
        "research_coverage": ScoreResult.count(len(covered & expected_topics), len(expected_topics)),
        "source_quality": ScoreResult.count(len(suitable_origins & expected_origins), len(expected_origins)),
        "supported_claims": ScoreResult.count(citations.supported_claims,
                                              citations.supported_claims + citations.unsupported_claims),
        "research_completeness": ScoreResult.count(
            sum(finding.required for finding in findings_present) + len(covered & case.gaps.keys()),
            required_count + len(case.gaps),
        ),
    }
    if required_count < len(case.findings):
        results["supporting_findings"] = ScoreResult.count(
            sum(not finding.required for finding in findings_present), len(case.findings) - required_count,
        )
    if judge is not None:
        context = tuple(item.content for item in present.values())
        body = report.model_dump_json()
        for metric in JUDGE_METRICS:
            results[f"deepeval.{metric}"] = judge.measure(metric, case.question, body, context)
    return results


def break_citation(report: ResearchReport) -> None:
    """Keep the report valid while removing an entire required evidence link."""
    if report.key_findings:
        report.key_findings[0] = report.key_findings[0].model_copy(update={"evidence_ids": [UUID(int=0)]})
    elif report.disagreements:
        sides = report.disagreements[0].viewpoints
        sides[0] = sides[0].model_copy(update={"evidence_ids": [UUID(int=0)]})
    else:
        report.limitations.clear()


def run_fixture_suite(dataset: EvaluationDataset, profile: Profile, *, regression_case: str | None = None,
                      judge: DeepEvalAdapter | None = None,
                      candidates: dict[str, CandidateReport] | None = None) -> EvaluationSuite:
    cases = dataset.select(profile)
    if regression_case is not None and regression_case not in {case.id for case in cases}:
        raise ValueError("Regression case is outside the selected profile")
    rows = []
    for case in cases:
        components = None
        if candidates is not None:
            candidate = candidates.get(case.id)
            if candidate is None:
                rows.append(CaseResult(case_id=case.id, metrics={
                    name: ScoreResult(status="unavailable", reason="candidate_missing") for name in FIXED_METRICS
                }))
                continue
            report, evidence, sources = candidate.report, candidate.evidence, candidate.sources
            if candidate.plan is not None or candidate.search_results is not None:
                components = candidate
        else:
            report, evidence, sources = fixture_report(case)
        if case.id == regression_case:
            break_citation(report)
        try:
            metrics = evaluate_report(case, report, evidence, sources, judge=judge)
            if components is not None:
                metrics.update(evaluate_components(case, plan=components.plan, search_results=components.search_results,
                                                   pages=components.sources))
        except ValueError:
            metrics = {name: ScoreResult(status="error", reason="candidate_invalid") for name in FIXED_METRICS}
        rows.append(CaseResult(case_id=case.id, metrics=metrics))
    return EvaluationSuite(dataset_version=dataset.version, profile=profile, cases=rows, judge_enabled=judge is not None,
                           model_version="candidate" if candidates is not None else "fixture-v1")
