from collections.abc import Callable
from datetime import datetime, timezone

from pydantic import ValidationError

from agent_research.research.schemas import SearchResult

from .normalize import clean_query, clean_url


class SearchFailure(ValueError):
    pass


class TavilySearchProvider:
    def __init__(self, search: Callable[[str], object], *, now: Callable[[], datetime] | None = None):
        self._search = search
        self._now = now or (lambda: datetime.now(timezone.utc))

    def search(self, query: str) -> list[SearchResult]:
        cleaned = clean_query(query)
        if cleaned is None:
            raise SearchFailure("invalid_search_query")
        try:
            reply = self._search(cleaned)
        except Exception:
            raise SearchFailure("search_provider_failed") from None
        if not isinstance(reply, dict) or not isinstance(reply.get("results"), list):
            raise SearchFailure("invalid_search_reply")

        results = {}
        retrieved = self._now()
        for row in reply["results"]:
            if not isinstance(row, dict):
                continue
            url = clean_url(row.get("url"))
            if url is None or url in results:
                continue
            title = row.get("title")
            content = row.get("content")
            published = row.get("published_at") or row.get("published_date")
            if isinstance(published, str):
                try:
                    published = datetime.fromisoformat(published)
                except ValueError:
                    published = None
            if not isinstance(published, datetime) or published.utcoffset() is None:
                published = None
            try:
                results[url] = SearchResult.model_validate({
                    "title": title.strip()[:500] if isinstance(title, str) and title.strip() else url,
                    "url": url, "snippet": content[:1000] if isinstance(content, str) else "",
                    "provider": "tavily", "published_at": published, "retrieved_at": retrieved,
                })
            except ValidationError:
                continue
        return list(results.values())
