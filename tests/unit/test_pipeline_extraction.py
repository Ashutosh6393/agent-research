from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from agent_research.research.schemas import SearchResult


def result():
    return SearchResult(title="Rail notice", url="https://rail.example/notice", snippet="",
                        provider="fixture", retrieved_at=datetime(2025, 5, 4, tzinfo=timezone.utc))


def test_extractor_blocks_non_public_redirect_before_second_request():
    from agent_research.tools.extraction.reader import ExtractionFailure, PageExtractor

    requests = []

    def request(message):
        requests.append(message)
        return httpx.Response(302, headers={"Location": "https://blocked.example/notice"})

    def resolve(host):
        return ["93.184.216.34"] if host == "rail.example" else ["127.0.0.1"]

    extractor = PageExtractor(resolver=resolve, transport=httpx.MockTransport(request),
                              read_text=lambda _: pytest.fail("Tried to parse a blocked page"))
    with pytest.raises(ExtractionFailure, match="blocked_destination"):
        extractor.extract(result())
    assert len(requests) == 1
    assert requests[0].url.host == "93.184.216.34"
    assert requests[0].headers["Host"] == "rail.example"
    assert requests[0].extensions["sni_hostname"] == "rail.example"


def test_extractor_hashes_normalized_text_from_local_fixture():
    from agent_research.tools.extraction.reader import PageExtractor

    def request(message):
        return httpx.Response(200, headers={"Content-Type": "text/html"},
                              content=b"<p>Service stopped on May 3.</p>")

    extractor = PageExtractor(resolver=lambda _: ["93.184.216.34"], transport=httpx.MockTransport(request),
                              read_text=lambda _: "Service stopped  on\nMay 3.")
    source = extractor.extract(result())
    assert source.extracted_content == "Service stopped on May 3."
    assert source.content_hash == sha256(b"Service stopped on May 3.").hexdigest()
    assert str(source.canonical_url) == "https://rail.example/notice"


def test_extractor_stops_oversized_page_before_parsing():
    from agent_research.tools.extraction.reader import ExtractionFailure, PageExtractor

    extractor = PageExtractor(resolver=lambda _: ["93.184.216.34"], max_bytes=5,
                              transport=httpx.MockTransport(lambda _: httpx.Response(
                                  200, headers={"Content-Type": "text/html"}, content=b"too large")),
                              read_text=lambda _: pytest.fail("Parsed oversized page"))
    with pytest.raises(ExtractionFailure, match="page_too_large"):
        extractor.extract(result())


def test_trafilatura_reads_rail_fixture_when_installed():
    pytest.importorskip("trafilatura", reason="Trafilatura must be available locally")
    from agent_research.tools.extraction.reader import read_article

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "research" / "rail_notice.html"
    article = read_article(fixture.read_text(encoding="utf-8"))
    assert article and "Service stopped on May 3." in article


def test_fetch_gate_denies_a_mixed_destination_before_transport():
    from agent_research.tools.extraction.reader import ExtractionFailure, PageExtractor

    extractor = PageExtractor(resolver=lambda _: ["93.184.216.34", "127.0.0.1"],
                              transport=httpx.MockTransport(lambda _: pytest.fail("Denied page was fetched")),
                              read_text=lambda _: pytest.fail("Denied page was parsed"))
    with pytest.raises(ExtractionFailure, match="blocked_destination"):
        extractor.extract(result())
