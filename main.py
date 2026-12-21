import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Run a fictional research case offline.")
    parser.add_argument("--offline", action="store_true", help="use fixed model and search replies")
    parser.add_argument("--case", help="fictional case name (default: train-pause)")
    parser.add_argument("--model-route", choices=("xai-first", "openai-only"),
                        help="model order for the offline xai-credit-switch demo")
    args = parser.parse_args()
    if not args.offline:
        if args.case is not None or args.model_route is not None:
            parser.error("--case and --model-route require --offline")
        print("Hello from agent-research!")
        return 0

    from src.offline import OfflineRunError, run_offline_case
    from src.offline_cases import CASES

    case = args.case or ("xai-credit-switch" if args.model_route else "train-pause")
    if case not in CASES:
        parser.error(f"unknown case {case!r}; choose from {', '.join(CASES)}")
    if args.model_route and case != "xai-credit-switch":
        parser.error("--model-route requires the xai-credit-switch case")
    try:
        report = run_offline_case(case, event_output=sys.stderr, route_mode=args.model_route or "xai-first")
    except OfflineRunError as error:
        print(error, file=sys.stderr)
        return 1
    print(report)
    print("\nOffline checks: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
