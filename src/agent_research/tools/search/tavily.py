from collections.abc import Callable
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr, ValidationError

from agent_research.reliability.errors import FailureCode, ProviderFailure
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
        except ProviderFailure:
            raise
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


class ConfiguredTavilyProvider:
    def __init__(self, api_key: SecretStr, max_results: int, transport: httpx.BaseTransport | None, *,
                 basic_only: bool = False, include_domains: tuple[str, ...] = ()):
        self._api_key = api_key
        self._max_results = max_results
        self._transport = transport
        self._basic_only = basic_only
        self._include_domains = include_domains

    def search(self, query: str) -> list[SearchResult]:
        return self.search_with_timeout(query, timeout_seconds=15)

    def search_with_timeout(self, query: str, *, timeout_seconds: float) -> list[SearchResult]:
        def fetch(clean: str) -> object:
            payload: dict[str, object] = {"query": clean, "max_results": self._max_results, "include_answer": False}
            if self._basic_only:
                payload.update(search_depth="basic", auto_parameters=False)
            if self._include_domains:
                payload.update(include_domains=list(self._include_domains), include_domains_mode="restrict")
            with httpx.Client(transport=self._transport, timeout=min(15, timeout_seconds), trust_env=False) as client:
                try:
                    reply = client.post(
                        "https://api.tavily.com/search",
                        headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
                        json=payload,
                    )
                except httpx.TimeoutException:
                    raise ProviderFailure(FailureCode.TIMEOUT, operation="search", provider="tavily") from None
                except httpx.ConnectError:
                    raise ProviderFailure(FailureCode.TEMPORARY, operation="search", provider="tavily") from None
                if reply.status_code == 429 or 500 <= reply.status_code < 600:
                    code = FailureCode.RATE_LIMIT if reply.status_code == 429 else FailureCode.TEMPORARY
                    try:
                        retry_after = float(reply.headers["retry-after"])
                    except (KeyError, ValueError):
                        retry_after = None
                    raise ProviderFailure(code, operation="search", provider="tavily", retry_after=retry_after)
                reply.raise_for_status()
                return reply.json()

        results = TavilySearchProvider(fetch).search(query)
        if not self._include_domains:
            return results
        return [row for row in results if row.url.host in self._include_domains]


def create_tavily_provider(*, api_key: SecretStr, max_results: int = 5,
                           transport: httpx.BaseTransport | None = None,
                           basic_only: bool = False,
                           include_domains: tuple[str, ...] = ()) -> ConfiguredTavilyProvider:
    if transport is None and not api_key.get_secret_value():
        raise ValueError("Tavily credentials are required for live use")
    if not 1 <= max_results <= 10:
        raise ValueError("Search result count must be between 1 and 10")
    domains = tuple(dict.fromkeys(domain.casefold().rstrip(".") for domain in include_domains))
    for domain in domains:
        url = f"https://{domain}/"
        if clean_url(url) != url or urlsplit(url).hostname != domain:
            raise ValueError("Use a public host name without a scheme, port, or path")
    return ConfiguredTavilyProvider(api_key, max_results, transport, basic_only=basic_only, include_domains=domains)
