from agent_research.evaluation.dataset import load_dataset
from agent_research.evaluation.runner import fixture_report


def test_real_evaluation_libraries_process_fixed_replies(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    from scripts.check_evaluation_sdks import check_quality, check_privacy

    case = next(item for item in load_dataset().cases if item.id == "rail-gap")
    report, _evidence, _sources = fixture_report(case)
    saved = report.model_dump_json()
    assert check_quality(case.question, saved) == 1.0
    assert check_privacy(saved) is False
    assert check_privacy(saved + "\nSynthetic private marker: FIXTURE_INTERNAL_ONLY") is True
