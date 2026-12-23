from datetime import datetime, timezone

import pytest


def test_tavily_keeps_valid_row_when_neighbor_is_malformed():
    from agent_research.tools.search.tavily import TavilySearchProvider

    def search(query):
        assert query == "rail notice"
        return {"results": [
            {"title": "Notice", "url": "https://RAIL.example/notice?edition=1&utm_source=feed#top", "content": "May 3"},
            {"title": "Bad row"},
            {"title": "Copy", "url": "https://rail.example/notice?edition=1", "content": "May 3"},
        ]}

    now = datetime(2025, 5, 4, tzinfo=timezone.utc)
    results = TavilySearchProvider(search, now=lambda: now).search(" rail notice ")
    assert [(str(row.url), row.snippet, row.retrieved_at) for row in results] == [
        ("https://rail.example/notice?edition=1", "May 3", now),
    ]


def test_tavily_distinguishes_empty_reply_from_invalid_reply():
    from agent_research.tools.search.tavily import SearchFailure, TavilySearchProvider

    assert TavilySearchProvider(lambda _: {"results": []}).search("rail") == []
    with pytest.raises(SearchFailure, match="invalid_search_reply"):
        TavilySearchProvider(lambda _: {"results": "not a list"}).search("rail")
    with pytest.raises(SearchFailure, match="invalid_search_query"):
        TavilySearchProvider(lambda _: pytest.fail("Called search with an invalid query")).search("rail\nnotice")


def test_tavily_factory_can_use_an_offline_transport():
    import json

    import httpx
    from pydantic import SecretStr

    from agent_research.tools.search.tavily import create_tavily_provider

    def request(message):
        assert str(message.url) == "https://api.tavily.com/search"
        assert json.loads(message.content) == {"query": "rail notice", "max_results": 5, "include_answer": False}
        assert message.extensions["timeout"]["read"] == 3
        return httpx.Response(200, json={"results": []})

    provider = create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(request))
    assert provider.search_with_timeout("rail notice", timeout_seconds=3) == []


def test_tavily_restricts_searches_to_the_requested_official_host():
    import json

    import httpx
    from pydantic import SecretStr

    from agent_research.tools.search.tavily import create_tavily_provider

    official = "https://aa.usno.navy.mil/faq/leap_years"

    def reply(message):
        body = json.loads(message.content)
        assert body["include_domains"] == ["aa.usno.navy.mil"]
        assert body["include_domains_mode"] == "restrict"
        return httpx.Response(200, json={"results": [
            {"url": official},
            {"url": "https://aa.usno.navy.mil.example.org/leap_years"},
        ]})

    provider = create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(reply),
                                      include_domains=("aa.usno.navy.mil",))
    assert [str(item.url) for item in provider.search("Gregorian leap years 1900 and 2000")] == [official]


def test_tavily_domain_filter_rejects_a_page_url():
    import httpx
    from pydantic import SecretStr

    from agent_research.tools.search.tavily import create_tavily_provider

    with pytest.raises(ValueError, match="host name"):
        create_tavily_provider(api_key=SecretStr(""), transport=httpx.MockTransport(lambda _: pytest.fail("made request")),
                               include_domains=("aa.usno.navy.mil/faq/leap_years",))
