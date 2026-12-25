"""Every finding must reach the checker within the planned calls. The conclusion comes last."""

import json
from types import SimpleNamespace

import pytest

from agent_research.agent.nodes.quality import ClaimReviews
from agent_research.agent.nodes.quality_steps import QualitySteps


@pytest.mark.parametrize(("count", "largest"), [(14, 6), (18, 6), (20, 7), (25, 9)])
def test_three_checks_reach_every_finding(count, largest):
    groups = []

    def reply(task, schema, **options):
        claims = json.loads(task)["claims"]
        groups.append([claim["index"] for claim in claims])
        return ClaimReviews.model_validate({"reviews": [
            {"index": claim["index"], "verdict": "supported", "citation_choices": [claim["index"] + 1]}
            for claim in claims]})

    calls = SimpleNamespace(reply=reply, model=None, can_reserve=lambda steps: len(groups) < 3)
    steps = QualitySteps(SimpleNamespace(), calls, SimpleNamespace(time_left=lambda: 100.0))
    steps.full_report = True
    claims = [{"index": index, "statement": f"Point {index}", "evidence_ids": [],
               "citation_options": [{"choice": index + 1}]} for index in range(count)]
    reviews = steps._check("Check.", {}, claims, [])
    assert sorted(row.index for row in reviews) == list(range(count))
    assert len(groups) == 3 and max(map(len, groups)) <= largest
