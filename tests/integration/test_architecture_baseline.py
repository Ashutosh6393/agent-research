"""Hold the workflow that existed before the architecture update to its saved behavior."""

import json
from copy import deepcopy
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]

ROUND = ["search", "extract", "assess"]


@pytest.mark.parametrize(("case", "steps", "model_calls", "searches", "pages"), [
    ("rail-notice", ["plan", "search", "extract", "synthesize", "verify"], ["ResearchPlan", "ReportDraft"], 1, 1),
    ("rail-follow-up", ["plan", *ROUND, *ROUND, "synthesize", "verify"],
     ["ResearchPlan", "EvidenceReview", "FollowUp", "EvidenceReview", "ReportDraft", "ClaimReviews"], 2, 2),
    ("rail-conflict", ["plan", *ROUND, "synthesize", "verify"], None, 1, 2),
])
def test_rail_case_matches_the_saved_baseline(owned_store, case, steps, model_calls, searches, pages):
    from scripts.record_workflow_baseline import BASELINE, capture_case, differences

    _, store, owner, _ = owned_store
    current = capture_case(store, owner, case)
    assert current["steps"] == steps
    assert model_calls is None or current["model_calls"] == model_calls
    assert (current["searches"], current["pages"]) == (searches, pages)
    # Each fixed reply costs one cent.
    assert Decimal(current["spend_usd"]) == Decimal("0.01") * len(current["model_calls"])
    assert (current["worker_claims"], current["saved_reports"]) == (1, 1)

    report = current["report"]["report"]["data"]
    cited = [*report["key_findings"], *(side for item in report["disagreements"] for side in item["viewpoints"])]
    assert cited and all(item["evidence_ids"] for item in cited)
    assert current["report"]["sources"] and current["report"]["citations"]

    saved = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert differences(saved["cases"][case], current) == []


def test_public_routes_match_the_saved_baseline():
    from scripts.record_workflow_baseline import BASELINE, public_routes

    routes = public_routes()
    assert routes["/api/v1/research"] == ["get", "post"]
    assert routes == json.loads(BASELINE.read_text(encoding="utf-8"))["routes"]


def test_older_job_paths_return_the_same_report(owned_store):
    from scripts.record_workflow_baseline import HEADERS, local_app, run_case

    _, store, owner, _ = owned_store
    job, _, _ = run_case(store, owner, "rail-notice")
    with TestClient(local_app(store, owner)) as api:
        for ending in ("", "/report"):
            current = api.get(f"/api/v1/research/{job}{ending}", headers=HEADERS)
            older = api.get(f"/research/jobs/{job}{ending}", headers=HEADERS)
            assert current.status_code == older.status_code == 200
            assert current.json() == older.json()


def test_a_lost_citation_is_reported_as_a_difference():
    from scripts.record_workflow_baseline import BASELINE, differences

    saved = json.loads(BASELINE.read_text(encoding="utf-8"))["cases"]["rail-notice"]
    changed = deepcopy(saved)
    changed["report"]["citations"] = []
    assert differences(saved, saved) == []
    assert differences(saved, changed) == ["report.citations"]
