import re
from ipaddress import ip_address
from unicodedata import category
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit


def clean_query(value: str) -> str | None:
    if any(category(char).startswith("C") or category(char) in {"Zl", "Zp"} for char in value):
        return None
    query = value.strip()
    return query if 1 <= len(query) <= 300 else None


def public_address(value: str) -> bool:
    address = ip_address(value)
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return address.is_global and not (address.is_multicast or address.is_reserved)


def clean_url(value: object) -> str | None:
    if not isinstance(value, str) or not 1 <= len(value) <= 2048:
        return None
    if any(char.isspace() or category(char).startswith("C") or char == "\\" for char in value):
        return None
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or parts.hostname is None or parts.username is not None:
            return None
        port = parts.port
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii").lower()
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
        if not public_address(host):
            return None
        host = f"[{address.compressed}]" if address.version == 6 else address.compressed

    default_port = 443 if parts.scheme == "https" else 80
    if port not in (None, default_port):
        return None
    query = "&".join(
        field for field in parts.query.split("&")
        if not unquote_plus(field.partition("=")[0]).casefold().startswith("utm_")
        and unquote_plus(field.partition("=")[0]).casefold() not in {"fbclid", "gclid"}
    )
    return urlunsplit((parts.scheme, host, quote(parts.path or "/", safe="/%:@!$&'*+,;=-._~"),
                       quote(query, safe="/%?:@!$&'*+,;=-._~[]"), ""))
