"""Score saved pilot reports using only their saved excerpts and a local case file."""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agent_research.evaluation.dataset import load_dataset
from agent_research.evaluation.runner import evaluate_report
from agent_research.research.schemas import Evidence, ResearchReport
from agent_research.research.schemas.evidence import SourceLink


class SavedSourceLink(SourceLink):
    model_config = ConfigDict(extra="ignore")


class SavedCandidate(BaseModel):
    report: ResearchReport
    evidence: list[Evidence]
    sources: list[SavedSourceLink]


class SavedRun(BaseModel):
    dataset: str
    case: str
    strategy: str
    candidate: SavedCandidate | None = None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    cases = {case.id: case for case in dataset.cases}
    with args.results.open(encoding="utf-8") as saved:
        for line in saved:
            row = SavedRun.model_validate_json(line)
            if row.case not in cases:
                parser.error(f"No scoring case for {row.case}")
            scores = None
            if row.candidate is not None:
                candidate = row.candidate
                metrics = evaluate_report(cases[row.case], candidate.report, candidate.evidence, candidate.sources)
                scores = {name: score.model_dump(mode="json") for name, score in metrics.items()}
            print(json.dumps({"original_dataset": row.dataset, "scoring_dataset": dataset.version,
                              "case": row.case, "strategy": row.strategy, "scores": scores}))


if __name__ == "__main__":
    main()
