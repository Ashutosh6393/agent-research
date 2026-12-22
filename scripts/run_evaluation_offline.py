"""Score fixed research cases and compare them with a versioned local baseline."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from agent_research.evaluation.baseline import compare
from agent_research.evaluation.dataset import DEFAULT_DATASET, load_dataset
from agent_research.evaluation.deepeval import DeepEvalAdapter
from agent_research.evaluation.runner import CandidateReport, EvaluationSuite, run_fixture_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["fast", "full"], default="fast")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--write-baseline", type=Path)
    parser.add_argument("--candidates", type=Path, help="Local JSON mapping case IDs to report, evidence, and sources.")
    parser.add_argument("--regression-case", help="Break one fixture citation to verify the regression gate.")
    args = parser.parse_args()
    dataset = load_dataset()
    candidates = None
    if args.candidates:
        if args.regression_case or args.write_baseline:
            parser.error("Candidate scoring cannot be combined with baseline creation or a seeded regression.")
        try:
            candidates = TypeAdapter(dict[str, CandidateReport]).validate_json(args.candidates.read_bytes())
        except (OSError, ValidationError):
            parser.error("The local candidate file could not be read or did not match the report format.")
    candidate = run_fixture_suite(dataset, args.profile, regression_case=args.regression_case, candidates=candidates)
    if args.write_baseline:
        if args.regression_case or any(
            result.status == "error" or (result.score is not None and result.score != 1)
            for case in candidate.cases for result in case.metrics.values()
        ):
            parser.error("Only a passing fixture suite can seed a baseline.")
        with args.write_baseline.open("x", encoding="utf-8") as handle:
            handle.write(candidate.model_dump_json(indent=2) + "\n")
        return

    baseline_path = args.baseline or DEFAULT_DATASET.with_name(f"baseline-{args.profile}-v1.json")
    baseline = EvaluationSuite.model_validate_json(baseline_path.read_text(encoding="utf-8"))
    comparison = compare(baseline, candidate)
    print(json.dumps({
        "dataset": candidate.dataset_version, "evaluator": candidate.evaluator_version,
        "profile": candidate.profile, "cases": len(candidate.cases),
        "metrics": sum(len(case.metrics) for case in candidate.cases), "passed": comparison.passed,
        "changes": [change.model_dump(mode="json") for change in comparison.changes],
        "optional_judge": DeepEvalAdapter().measure("faithfulness", "", "", ()).status,
    }, indent=2))
    if not comparison.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
