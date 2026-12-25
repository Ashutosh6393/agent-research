"""Show text from models and web pages without letting it format the page."""

import re
from datetime import datetime
from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit

PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")
# An invisible joiner stops web addresses, emails, and :names: from turning into links or icons.
JOINER = "\u2060"
LIVE = re.compile(r"(:|@|\bwww(?=\.))", re.IGNORECASE)

Color = Literal["blue", "gray", "green", "orange", "red", "yellow"]
STATUS: dict[str, tuple[str, Color]] = {
    "queued": ("Waiting to start", "gray"), "running": ("Researching", "blue"),
    "awaiting_approval": ("Waiting for you", "orange"), "completed": ("Done", "green"),
    "partial": ("Done with gaps", "yellow"), "failed": ("Failed", "red"), "timed_out": ("Ran out of time", "red"),
    "canceled": ("Canceled", "gray"), "rejected": ("Rejected", "gray"), "expired": ("Approval expired", "gray"),
}
STAGE = {
    "queued": "Waiting for a worker", "plan": "Planning the research", "act": "Researching",
    "search": "Searching the web", "extract": "Reading pages", "assess": "Checking the evidence",
    "synthesize": "Writing the report", "verify": "Checking every claim",
}


def plain(value: object) -> str:
    """Escape text for the few places where Streamlit always reads Markdown, such as labels."""
    text = LIVE.sub(lambda match: match[0] + JOINER, " ".join(str(value).split()))
    return PUNCTUATION.sub(r"\\\1", text)


def cost_text(cost: dict | None) -> str | None:
    """Say what the model calls cost. A call without a known price is never counted as free."""
    if not cost:
        return None
    if cost["unpriced_calls"] == cost["calls"]:
        return "Model cost: unknown"
    usd = Decimal(str(cost["usd"]))
    if 0 < usd < Decimal("0.001"):
        return "Model cost: under $0.001"
    return f"Model cost: {'at least' if cost['unpriced_calls'] else 'about'} ${usd:.3f}"


def web_link(url: object) -> tuple[str, str] | None:
    """Return the address and its site name, or nothing if it is not a normal web page."""
    try:
        parts = urlsplit(str(url))
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not host or parts.username or parts.password:
        return None
    return str(url), host


PAPERS = ("arxiv.org", "doi.org", "aclanthology.org", "openreview.net", "nature.com", "science.org", "ieee.org", "acm.org",
          "sciencedirect.com", "springer.com", "nih.gov", "semanticscholar.org", "ssrn.com", "biorxiv.org", "plos.org")


def page_type(host: str) -> str:
    """Name the kind of page from its address, so a page or a model cannot claim to be research."""
    def on(*sites: str) -> bool:
        return any(host == site or host.endswith(f".{site}") for site in sites)

    if on(*PAPERS):
        return "Research paper"
    if on("github.com", "gitlab.com"):
        return "Code"
    if on("youtube.com", "youtu.be", "vimeo.com"):
        return "Video"
    return "Documentation" if host.startswith(("docs.", "developer.", "developers.")) else "Article"


def when(value: str) -> str:
    moment = datetime.fromisoformat(value)
    return f"{moment.day} {moment:%b %Y, %H:%M} UTC"
