"""Check search data without opening any of its links."""

import json
import re
from datetime import datetime, timezone
from ipaddress import ip_address
from typing import TypedDict
from unicodedata import category
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit


class Source(TypedDict):
    id: str
    url: str
    title: str
    excerpts: list[str]
    retrieved_at: str
    published_at: str
    origin: str


def clean_query(value: object) -> str | None:
    if not isinstance(value, str) or any(
        category(char).startswith("C") or category(char) in {"Zl", "Zp"} for char in value
    ):
        return None
    query = value.strip()
    return query if 1 <= len(query) <= 300 else None


def clean_url(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 2048:
        return None
    if any(char.isspace() or category(char).startswith("C") or char == "\\" for char in value):
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
        if parts.scheme not in {"http", "https"} or host is None or parts.username is not None:
            return None
        host = host.rstrip(".").encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError):
        return None
    try:
        address = ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (len(labels) < 2 or labels[-1].isdigit() or labels[-1] in {"local", "localhost", "internal", "home", "lan"}
                or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)):
            return None
    else:
        if not address.is_global or address.is_multicast:
            return None
        host = f"[{address.compressed}]" if address.version == 6 else address.compressed

    default_port = 443 if parts.scheme == "https" else 80
    authority = host if port in (None, default_port) else f"{host}:{port}"
    query = "&".join(
        field for field in parts.query.split("&")
        if not unquote_plus(field.partition("=")[0]).casefold().startswith("utm_")
        and unquote_plus(field.partition("=")[0]).casefold() not in {"fbclid", "gclid"}
    )
    # Keep document parameters intact and encode Markdown link delimiters.
    path = quote(parts.path or "/", safe="/%:@!$&'*+,;=-._~")
    query = quote(query, safe="/%?:@!$&'*+,;=-._~[]")
    return urlunsplit((parts.scheme, authority, path, query, ""))


def text_field(row, key):
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


def collect_sources(rows: list, prior: list[Source], branch_id: int):
    sources: dict[str, Source] = {
        source["url"]: {**source, "excerpts": list(source["excerpts"])} for source in prior
    }
    added = []
    skipped = 0
    retrieved_at = datetime.now(timezone.utc).isoformat()
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        url = clean_url(row.get("url"))
        excerpt = text_field(row, "content")
        if not url or not excerpt:
            skipped += 1
            continue
        source = sources.get(url)
        if source is None:
            source = Source(id=f"A{branch_id + 1}-S{len(sources) + 1}", url=url, title=text_field(row, "title"),
                            excerpts=[], retrieved_at=retrieved_at,
                            published_at=text_field(row, "published_date") or text_field(row, "published_at"),
                            origin=text_field(row, "origin"))
            sources[url] = source
        if excerpt not in source["excerpts"]:
            source["excerpts"].append(excerpt)
            added.append(json.dumps({"source_id": source["id"], "url": url, "title": source["title"],
                                     "published_at": source["published_at"], "excerpt": excerpt}, ensure_ascii=False))
    return list(sources.values()), added, skipped
