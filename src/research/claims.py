"""Check claim references and render only links from retrieved source records."""

import html
import json
import re
from typing import TypedDict

from pydantic import ValidationError

from src.research.evidence import Source, clean_url
from src.schemas.replies import ClaimReply, EvidenceReply, VerdictReply


_LINK = re.compile(r"!?\[([^\]\n]+)\]\(([^\s)]+)\)")
_ADDRESS = re.compile(r"(?i)(?:https?://|www\.|(?:file|javascript|data|mailto|ftp):|//)[^\s<>]*")


class Reference(TypedDict):
    url: str
    quote: str
    label: str


class DraftClaim(TypedDict):
    text: str
    checkable: bool
    evidence: list[Reference]


class CheckedReference(TypedDict):
    id: str
    source_id: str
    quote: str
    label: str


class CheckedClaim(TypedDict):
    id: str
    text: str
    checkable: bool
    evidence: list[CheckedReference]


def normalized(text):
    return " ".join(text.split())


def plain_text(text):
    label_only = _LINK.sub(r"\1", html.unescape(text))
    return normalized(_ADDRESS.sub("", label_only))


def markdown_text(text):
    safe = html.escape(plain_text(text), quote=False)
    return re.sub(r"([\\`*_[\]{}()#+!|~])", r"\\\1", safe)


def json_record(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def join_claims(branches):
    sources: dict[str, Source] = {}
    claims: dict[str, CheckedClaim] = {}
    for branch in branches:
        local = {source["id"]: source for source in branch.get("sources", [])}
        for source in local.values():
            url = source["url"]
            if url not in sources:
                sources[url] = {**source, "id": f"S{len(sources) + 1}", "excerpts": list(source["excerpts"])}
            else:
                kept = sources[url]["excerpts"]
                for excerpt in source["excerpts"]:
                    if excerpt not in kept:
                        kept.append(excerpt)

        for draft in branch.get("sections", []):
            for candidate in read_draft(draft, local):
                key = candidate["text"].casefold()
                if key not in claims:
                    claims[key] = {"id": f"C{len(claims) + 1}", "text": candidate["text"],
                                   "checkable": candidate["checkable"], "evidence": []}
                merged = claims[key]
                merged["checkable"] = merged["checkable"] and candidate["checkable"]
                for reference in candidate["evidence"]:
                    source_id = sources[reference["url"]]["id"]
                    evidence = merged["evidence"]
                    if not any(item["source_id"] == source_id and item["quote"] == reference["quote"] for item in evidence):
                        evidence.append({"id": f"E{len(evidence) + 1}", "source_id": source_id,
                                         "quote": reference["quote"], "label": reference["label"]})
    return list(sources.values()), list(claims.values())


def read_draft(draft, local) -> list[DraftClaim]:
    structured = json_record(draft)
    if isinstance(structured.get("claims"), list):
        return [checked for item in structured["claims"][:16] if (checked := check_claim(item, local))]
    if draft.lstrip().startswith(("{", "[", "```")):
        return []

    # Older drafts may contain Markdown. Keep them as notes with matched links only.
    allowed = {source["url"] for source in local.values()}
    claims: list[DraftClaim] = []
    for line in draft.splitlines()[:32]:
        if line.lstrip().startswith("#"):
            continue
        references: list[Reference] = []
        for link in _LINK.finditer(line):
            url = clean_url(link[2])
            if url is not None and url in allowed:
                references.append({"url": url, "quote": "", "label": plain_text(link[1])})
        text = plain_text(_LINK.sub("", line.lstrip(" -*"))).strip(" .,:;")
        if text:
            # Preserve sentence punctuation for plain notes.
            text = text + "." if line.rstrip().endswith(".") and not references else text
            claims.append({"text": text, "evidence": references, "checkable": False})
    return claims


def check_claim(item, local) -> DraftClaim | None:
    try:
        claim = ClaimReply.model_validate(item)
    except ValidationError:
        return None
    text = plain_text(claim.text)
    if not text:
        return None
    proposed = claim.evidence
    evidence: list[Reference] = []
    for reference in proposed[:8]:
        try:
            citation_reply = EvidenceReply.model_validate(reference)
        except ValidationError:
            continue
        source = local.get(citation_reply.source_id)
        quote = citation_reply.quote
        if source is None:
            continue
        if any(normalized(quote) in normalized(excerpt) for excerpt in source["excerpts"]):
            evidence.append({"url": source["url"], "quote": normalized(quote), "label": ""})
    return {"text": text, "evidence": evidence, "checkable": bool(evidence) and len(evidence) == len(proposed)}


def review_payload(claims):
    return [{"claim_id": claim["id"], "text": claim["text"], "evidence": [
        {"evidence_id": ref["id"], "source_id": ref["source_id"], "quote": ref["quote"]}
        for ref in claim["evidence"] if claim["checkable"] and ref["quote"]
    ]} for claim in claims]


def read_verdicts(text, sent):
    allowed = {(claim["claim_id"], ref["evidence_id"]) for claim in sent for ref in claim["evidence"]}
    proposed = json_record(text).get("verdicts")
    verdicts = {}
    conflicts = {}
    for item in proposed if isinstance(proposed, list) else []:
        try:
            verdict = VerdictReply.model_validate(item)
        except ValidationError:
            continue
        key = (verdict.claim_id, verdict.evidence_id)
        value = verdict.verdict
        if key in allowed:
            verdicts[key] = value if verdicts.get(key, value) == value else "unresolved"
            if value == "supports":
                conflicts.setdefault(key, set()).update(verdict.conflicts_with)
    backed = {key[0] for key, value in verdicts.items() if value == "supports"}
    return [{"claim_id": key[0], "evidence_id": key[1], "verdict": value,
             "conflicts_with": sorted((conflicts.get(key, set()) & backed) - {key[0]}) if value == "supports" else []}
            for key, value in verdicts.items()]


def render_brief(topic, sources, claims, verdicts, search_statuses, *, stop_reason=None):
    source_by_id = {source["id"]: source for source in sources}
    decisions = {(entry["claim_id"], entry["evidence_id"]): entry["verdict"] for entry in verdicts}
    conflicting_claims = set()
    for entry in verdicts:
        if entry["conflicts_with"]:
            conflicting_claims.add(entry["claim_id"])
            conflicting_claims.update(entry["conflicts_with"])
    supported, disputed, gaps = [], [], []
    for claim in claims:
        refs = claim["evidence"]
        backs = [ref for ref in refs if decisions.get((claim["id"], ref["id"])) == "supports"]
        opposes = [ref for ref in refs if decisions.get((claim["id"], ref["id"])) == "contradicts"]
        if backs and (opposes or claim["id"] in conflicting_claims):
            disputed.append(f"- {markdown_text(claim['text'])}")
            for label, entries in (("Supports", backs), ("Contradicts", opposes)):
                for ref in entries:
                    source = source_by_id[ref["source_id"]]
                    disputed.append(f"  - {label}: {citation(source, ref)} · {markdown_text(ref['quote'])}")
        elif backs:
            links = unique_links(backs, source_by_id)
            origins = {source_by_id[ref["source_id"]]["origin"] for ref in backs}
            note = " (one linked source)" if len(links) == 1 else " (separate origins unconfirmed)" if "" in origins or len(origins) < 2 else ""
            supported.append(f"- {markdown_text(claim['text'])} {' '.join(links)}{note}")
        else:
            links = unique_links(refs, source_by_id)
            gaps.append(f"- {markdown_text(claim['text'])}" + (f" {' '.join(links)}" if links else ""))

    if stop_reason and not re.fullmatch(r"[a-z_]+", stop_reason):
        stop_reason = "run_failed"
    title = f"# {markdown_text(topic)}" if not stop_reason else f"# {'Partial brief' if claims else 'Research stopped'}\n\nReason: {stop_reason}"
    sections = [title]
    if supported:
        sections.append("## Claims and sources\n\n" + "\n".join(supported))
    if disputed:
        sections.append("## Disputed\n\n" + "\n".join(disputed))
    gap_messages = {
        "no_results": "A search returned no results.",
        "no_usable_sources": "A search returned results, but none had a usable link and excerpt.",
        "search_failed": "A search failed before returning usable results.",
    }
    gaps.extend(f"- {message}" for status, message in gap_messages.items() if status in search_statuses)
    if gaps or not claims:
        sections.append("## What to check before filming\n\n**Needs checking**\n\n"
                        + ("\n".join(gaps) or "No evidence could be verified."))
    return "\n\n".join(sections)


def citation(source, reference):
    label = markdown_text(reference["label"] or source["title"] or source["id"])
    return f"[{label or source['id']}]({source['url']})"


def unique_links(refs, sources):
    links = {}
    for ref in refs:
        key = ref["source_id"]
        links.setdefault(key, citation(sources[key], ref))
    return list(links.values())
