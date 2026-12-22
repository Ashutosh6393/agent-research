from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
from time import monotonic
from urllib.parse import urljoin, urlsplit

import httpx

from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import SearchResult, Source

from .url_policy import ExtractionFailure as ExtractionFailure
from .url_policy import checked_destination, resolve_host


def read_article(html: str) -> str | None:
    try:
        from trafilatura import extract  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        raise ExtractionFailure("parser_unavailable") from None
    return extract(html, include_comments=False, include_tables=True)


class PageExtractor:
    def __init__(self, *, resolver: Callable[[str], list[str]] = resolve_host,
                 transport: httpx.BaseTransport | None = None, read_text: Callable[[str], str | None] = read_article,
                 max_bytes: int = 2 * 1024 * 1024, max_redirects: int = 3, timeout_seconds: float = 10,
                 clock: Callable[[], float] = monotonic):
        self.resolver = resolver
        self.transport = transport
        self.read_text = read_text
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.timeout_seconds = timeout_seconds
        self.clock = clock

    def extract(self, result: SearchResult) -> Source:
        return self.extract_with_timeout(result, timeout_seconds=self.timeout_seconds)

    def extract_with_timeout(self, result: SearchResult, *, timeout_seconds: float) -> Source:
        deadline = self.clock() + min(self.timeout_seconds, timeout_seconds)
        url = str(result.url)
        for _ in range(self.max_redirects + 1):
            self._time_left(deadline)
            clean, host, address = checked_destination(url, self.resolver)
            try:
                response = self._read(clean, host, address, deadline)
            except httpx.TimeoutException:
                raise ProviderFailure(FailureCode.TIMEOUT, operation="page", provider="http") from None
            except httpx.ConnectError:
                raise ProviderFailure(FailureCode.TEMPORARY, operation="page", provider="http") from None
            except httpx.HTTPError:
                raise ExtractionFailure("page_fetch_failed") from None
            if isinstance(response, str):
                url = urljoin(clean, response)
                continue
            html, encoding = response
            self._time_left(deadline)
            text = self.read_text(html.decode(encoding, errors="replace"))
            text = " ".join(text.split()) if text else ""
            self._time_left(deadline)
            if not text:
                raise ExtractionFailure("no_page_text")
            return Source.model_validate({
                "canonical_url": clean, "title": result.title, "extraction_status": "success",
                "retrieval_timestamp": datetime.now(timezone.utc), "publication_date": result.published_at,
                "extracted_content": text, "content_hash": sha256(text.encode()).hexdigest(),
            })
        raise ExtractionFailure("redirect_limit")

    def _time_left(self, deadline: float) -> float:
        left = deadline - self.clock()
        if left <= 0:
            raise ExtractionFailure("page_timeout")
        return left

    def _read(self, url: str, host: str, address: str, deadline: float) -> str | tuple[bytes, str]:
        # Connect to the checked IP while keeping the real HTTP host and TLS name.
        target = httpx.URL(url).copy_with(host=address)
        with httpx.Client(transport=self.transport, trust_env=False, follow_redirects=False,
                          timeout=self._time_left(deadline)) as client:
            with client.stream(
                "GET", target, headers={"Host": urlsplit(url).netloc, "Accept-Encoding": "identity"},
                extensions={"sni_hostname": host},
            ) as response:
                if response.status_code in {301, 302, 303, 307, 308} and response.headers.get("location"):
                    return response.headers["location"]
                if response.status_code == 503:
                    raise ProviderFailure(FailureCode.TEMPORARY, operation="page", provider="http")
                if response.status_code != 200:
                    raise ExtractionFailure("page_fetch_failed")
                if response.headers.get("content-type", "").partition(";")[0].strip().lower() != "text/html":
                    raise ExtractionFailure("unsupported_content_type")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ExtractionFailure("unsupported_content_encoding")
                chunks = [response.content] if response.is_stream_consumed else response.iter_raw(chunk_size=65536)
                data = bytearray()
                for chunk in chunks:
                    self._time_left(deadline)
                    if len(data) + len(chunk) > self.max_bytes:
                        raise ExtractionFailure("page_too_large")
                    data.extend(chunk)
                return bytes(data), response.encoding or "utf-8"
