"""Check scripted briefs against the known facts in the offline cases."""

import re

from src.offline_cases import CASES
from src.research.evidence import clean_url


# Keep expected claims separate from the model's scripted replies.
EXPECTED_CLAIMS = {
    "train-pause": (
        ("Service stopped on May 3", "https://rail.example/service-notice"),
        ("A temporary bus route serves the closed stations", "https://rail.example/bus-note"),
        ("Sources checked on May 5",),
        ("The cause is unconfirmed.",),
    ),
    "station-history": (
        ("North Station opened in 1912", "https://archive.example/opening"),
        ("The platform was extended in 1931", "https://archive.example/platform"),
    ),
    "disputed-tunnel": (
        ("Both posts repeat one person's claim", "https://rail-history.example/post-a",
         "https://rail-history.example/post-b"),
        ("The claim remains unsupported",),
        ("does not prove there was no tunnel",),
    ),
    "no-evidence": (("could not verify",),),
    "evidence-checks": (
        ("## Claims and sources",),
        ("Service stopped on May 3", "https://rail.example/service-notice"),
        ("## What to check before filming",),
        ("An electrical fault caused the pause",),
    ),
    "disputed-evidence": (
        ("## Disputed",),
        ("Supports:", "https://rail.example/service-notice"),
        ("Contradicts:", "https://operator.example/update"),
    ),
}

EXPECTED_CLAIMS["xai-credit-switch"] = EXPECTED_CLAIMS["evidence-checks"]


def check_brief(case_name: str, report: str) -> list[str]:
    problems = []
    lines = report.splitlines()
    first_line = first_column = 0
    for claim, *links in EXPECTED_CLAIMS[case_name]:
        for index in range(first_line, len(lines)):
            line = lines[index]
            column = line.find(claim, first_column if index == first_line else 0)
            if column >= 0 and all(f"({link})" in line for link in links):
                first_line, first_column = index, column + len(claim)
                break
        else:
            problems.append(f"Missing or misplaced support for: {claim}")

    allowed_links = {clean_url(source.get("url")) for source in CASES[case_name].sources}
    links = set(re.findall(r"https?://[^\s)<>,]+", report))
    if links - allowed_links:
        problems.append("The brief contains an unknown source link.")
    return problems
