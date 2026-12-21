import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Run a fictional research case offline.")
    parser.add_argument("--offline", action="store_true", help="use fixed model and search replies")
    parser.add_argument("--case", help="fictional case name (default: train-pause)")
    args = parser.parse_args()
    if not args.offline:
        if args.case is not None:
            parser.error("--case requires --offline")
        print("Hello from agent-research!")
        return 0

    from src.offline import OfflineRunError, run_offline_case
    from src.offline_cases import CASES

    case = args.case or "train-pause"
    if case not in CASES:
        parser.error(f"unknown case {case!r}; choose from {', '.join(CASES)}")
    try:
        report = run_offline_case(case, event_output=sys.stderr)
    except OfflineRunError as error:
        print(error, file=sys.stderr)
        return 1
    print(report)
    print("\nOffline checks: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
