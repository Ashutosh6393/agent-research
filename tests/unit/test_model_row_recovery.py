from uuid import uuid4
from types import SimpleNamespace

import pytest
from pydantic import SecretStr, ValidationError

from agent_research.agent.nodes.quality import EvidenceReview
from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.llm.openai import create_openai_provider
from agent_research.reliability.errors import ProviderFailure


def test_review_keeps_valid_rows_when_a_neighbor_has_an_invalid_evidence_id():
    key = str(uuid4())
    assessment = {"evidence_id": key, "subquestion_id": "example", "relevance": "direct",
                  "credibility": "firsthand", "origin": "Calendar office"}
    invalid = {**assessment, "evidence_id": "invented"}
    review = EvidenceReview.model_validate({"assessments": [invalid, assessment]})
    assert [str(row.evidence_id) for row in review.assessments] == [key]
    with pytest.raises(ValidationError):
        EvidenceReview.model_validate({"assessments": [invalid]})


def test_draft_keeps_a_valid_finding_from_a_mixed_reply():
    key = str(uuid4())
    valid = {"statement": "The office published a notice.", "evidence_ids": [key], "confidence": 0.9}
    invalid = {**valid, "evidence_ids": ["invented"]}
    draft = ReportDraft.model_validate({"findings": [invalid, valid]})
    assert [row.statement for row in draft.findings] == [valid["statement"]]
    with pytest.raises(ValidationError):
        ReportDraft.model_validate({"findings": [invalid]})


def test_truncated_review_records_a_reason_without_the_provider_text(caplog):
    class Client:
        def with_structured_output(self, schema, **options):
            return self

        def invoke(self, messages):
            raw = SimpleNamespace(additional_kwargs={}, response_metadata={"finish_reason": "length"})
            return {"raw": raw, "parsed": None, "parsing_error": ValueError("private provider text")}

    provider = create_openai_provider(model_id="fixture", api_key=SecretStr("fixture"),
                                      model_factory=lambda **_: Client())
    with caplog.at_level("INFO"), pytest.raises(ProviderFailure, match="invalid_model_reply"):
        provider.generate_structured("private prompt", EvidenceReview)
    assert "schema=EvidenceReview reason=output_length" in caplog.text
    assert "private" not in caplog.text
