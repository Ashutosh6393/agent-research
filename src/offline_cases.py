"""Fictional research cases used by the offline demo."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class OfflineCase:
    name: str
    topic: str
    sources: tuple[dict[str, str], ...]
    brief_body: str
    filming_note: str
    expected_stop: str | None = None
    claims: tuple[dict, ...] = ()
    verdicts: tuple[dict, ...] = ()


CASES = {
    "train-pause": OfflineCase(
        name="train-pause",
        topic="Why did the city pause the new train service?",
        sources=(
            {"url": "https://rail.example/service-notice", "content":
             "May 4 notice: Service stopped on May 3. No cause is given."},
            {"url": "https://rail.example/bus-note", "content":
             "May 5 operations note: A temporary bus route serves the closed stations."},
        ),
        brief_body=(
            "## Claims and sources\n"
            "- Service stopped on May 3, per the [transit notice](https://rail.example/service-notice).\n"
            "- A temporary bus route serves the closed stations, per the [operations note](https://rail.example/bus-note).\n"
            "\nSources checked on May 5."
        ),
        filming_note="The cause is unconfirmed. Check for a new notice before filming.",
    ),
    "station-history": OfflineCase(
        name="station-history",
        topic="When did North Station open and extend its platform?",
        sources=(
            {"url": "https://archive.example/platform", "content": "The platform was extended in 1931."},
            {"url": "https://archive.example/opening", "content": "North Station opened in 1912."},
        ),
        brief_body=(
            "## Timeline and sources\n"
            "- North Station opened in 1912, per the [opening record](https://archive.example/opening).\n"
            "- The platform was extended in 1931, per the [works record](https://archive.example/platform)."
        ),
        filming_note="The 1931 date refers to the extension.",
    ),
    "disputed-tunnel": OfflineCase(
        name="disputed-tunnel",
        topic="Is the claim about a hidden rail tunnel backed by evidence?",
        sources=(
            {"url": "https://rail-history.example/post-a", "content": "A post repeats Casey's claim about a hidden tunnel."},
            {"url": "https://rail-history.example/post-b", "content": "A second post quotes the same claim by Casey."},
        ),
        brief_body=(
            "## Claims and sources\n"
            "- Both posts repeat one person's claim: [first post](https://rail-history.example/post-a) "
            "and [second post](https://rail-history.example/post-b)."
        ),
        filming_note=(
            "The claim remains unsupported by the available evidence. "
            "The lack of an archive record does not prove there was no tunnel."
        ),
    ),
    "no-evidence": OfflineCase(
        name="no-evidence",
        topic="Did an old station have a rooftop garden?",
        sources=(),
        brief_body="## Claims and sources\nThe search returned no useful sources.",
        filming_note="The brief could not verify whether the station had a rooftop garden.",
    ),
}

CASES.update({
    "repeated-search": replace(CASES["train-pause"], name="repeated-search", expected_stop="repeated_search"),
    "deadline": replace(CASES["train-pause"], name="deadline", expected_stop="deadline"),
    "evidence-checks": OfflineCase(
        name="evidence-checks",
        topic="What does the transit notice confirm about the rail pause?",
        sources=(
            {"url": "https://rail.example/service-notice", "title": "Transit notice",
             "content": "Service stopped on May 3. No cause was given."},
            {"url": "https://rail.example/service-notice?utm_source=feed#notice",
             "content": "Service stopped on May 3. No cause was given."},
            {"content": "A broken search row with no URL."},
        ),
        brief_body="",
        filming_note="",
        claims=(
            {"text": "Service stopped on May 3.", "evidence": [
                {"source_id": "A1-S1", "quote": "Service stopped on May 3."},
            ]},
            {"text": "An electrical fault caused the pause [unnamed post](https://invented.example/post).",
             "evidence": [{"source_id": "A1-S9", "quote": "An electrical fault."}]},
        ),
        verdicts=({"claim_id": "C1", "evidence_id": "E1", "verdict": "supports"},),
    ),
    "disputed-evidence": OfflineCase(
        name="disputed-evidence",
        topic="Which date did the train service stop?",
        sources=(
            {"url": "https://rail.example/service-notice", "title": "Transit notice",
             "origin": "City transit office", "content": "Service stopped on May 3."},
            {"url": "https://operator.example/update", "title": "Operator update",
             "origin": "Rail operator", "content": "Service stopped on May 4."},
        ),
        brief_body="",
        filming_note="",
        claims=({"text": "Service stopped on May 3.", "evidence": [
            {"source_id": "A1-S1", "quote": "Service stopped on May 3."},
            {"source_id": "A1-S2", "quote": "Service stopped on May 4."},
        ]},),
        verdicts=(
            {"claim_id": "C1", "evidence_id": "E1", "verdict": "supports"},
            {"claim_id": "C1", "evidence_id": "E2", "verdict": "contradicts"},
        ),
    ),
})

CASES["xai-credit-switch"] = replace(CASES["evidence-checks"], name="xai-credit-switch")
