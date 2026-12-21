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
