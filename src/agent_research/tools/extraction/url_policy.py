import socket
from collections.abc import Callable
from ipaddress import ip_address
from urllib.parse import urlsplit

from agent_research.tools.search.normalize import clean_url, public_address


class ExtractionFailure(ValueError):
    pass


def resolve_host(host: str) -> list[str]:
    return list({str(item[4][0]) for item in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)})


def checked_destination(url: str, resolver: Callable[[str], list[str]]) -> tuple[str, str, str]:
    clean = clean_url(url)
    if clean is None:
        raise ExtractionFailure("blocked_destination")
    host = urlsplit(clean).hostname
    if host is None:
        raise ExtractionFailure("blocked_destination")
    try:
        literal = ip_address(host)
    except ValueError:
        try:
            addresses = resolver(host)
        except OSError:
            raise ExtractionFailure("resolution_failed") from None
    else:
        addresses = [str(literal)]
    try:
        if not addresses or not all(public_address(address) for address in addresses):
            raise ExtractionFailure("blocked_destination")
    except ValueError as error:
        if isinstance(error, ExtractionFailure):
            raise
        raise ExtractionFailure("blocked_destination") from None
    return clean, host, addresses[0]
