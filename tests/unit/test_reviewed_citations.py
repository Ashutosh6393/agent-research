import json

import pytest

from agent_research.evaluation.dataset import EvaluationCase, load_dataset
from agent_research.evaluation.runner import evaluate_report, fixture_report
from agent_research.research.schemas import ResearchClaim


@pytest.mark.parametrize(("citation_url", "passage", "statement", "expected"), [
    ("https://manual.example/ttl", "Missing keys produce -2.", "TTL returns -2 for a missing key.", 1),
    ("https://manual.example/ttl", "The command uses seconds.", "TTL returns -2 for a missing key.", 0),
    ("https://other.example/ttl", "Missing keys produce -2.", "TTL returns -2 for a missing key.", 0),
    ("https://manual.example/ttl", "Missing keys produce -2.", "TTL returns null for a missing key.", 0),
])
def test_reviewed_alternative_requires_the_passage_and_the_correct_answer(citation_url, passage, statement, expected):
    case = EvaluationCase.model_validate({
        "id": "ttl-example", "family": "technical", "question": "What if a key is missing?",
        "sources": [{
            "id": "reference", "url": "https://redis.example/ttl", "title": "Redis manual", "origin": "Redis",
            "passage": "The command returns -2 if the key does not exist.",
            "reviewed_alternatives": [{"url": "https://manual.example/ttl", "passage": "Missing keys produce -2."}],
        }],
        "findings": [{
            "id": "missing", "topic": "missing", "statement": "TTL returns -2 when the key does not exist.",
            "aliases": ["TTL returns -2 for a missing key."], "references": ["reference"],
        }],
    })
    report, evidence, sources = fixture_report(case)
    source = type(sources[0]).model_validate({**sources[0].model_dump(), "canonical_url": citation_url, "domain": None})
    evidence[0].content = passage
    report.key_findings[0] = ResearchClaim(statement=statement, evidence_ids=[evidence[0].evidence_id], confidence=1)

    scores = evaluate_report(case, report, evidence, [source])

    assert scores["citation_integrity"].passed_items == 1
    assert scores["citation_support"].passed_items == expected
    assert scores["research_completeness"].passed_items == expected
    assert scores["source_quality"].passed_items == expected


def test_replay_scores_saved_excerpts_without_full_page_bodies(tmp_path, capsys):
    from scripts.replay_benchmark_offline import main

    dataset = load_dataset()
    case = next(row for row in dataset.cases if row.id == "csv-quoting")
    report, evidence, sources = fixture_report(case)
    saved_sources = []
    for source in sources:
        saved_sources.append({**source.model_dump(mode="json", exclude={"extracted_content"}),
                              "extraction_status": "success"})
    saved = {
        "dataset": dataset.version, "case": case.id, "strategy": "broad",
        "candidate": {
            "report": report.model_dump(mode="json"),
            "evidence": [part.model_dump(mode="json") for part in evidence],
            "sources": saved_sources,
        },
    }
    saved_path = tmp_path / "saved.jsonl"
    saved_path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(dataset.model_dump_json(), encoding="utf-8")

    main([str(saved_path), "--dataset", str(dataset_path)])

    result = json.loads(capsys.readouterr().out)
    assert result["scores"]["citation_support"]["score"] == 1
    assert result["scores"]["research_completeness"]["score"] == 1
    assert json.loads(saved_path.read_text(encoding="utf-8")) == saved
