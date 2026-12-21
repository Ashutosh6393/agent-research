from functools import cache

from langchain_tavily import TavilySearch

from src.config import get_settings


@cache
def tavily_search():
    settings = get_settings()
    return TavilySearch(max_results=settings.tavily_max_results, tavily_api_key=settings.tavily_api_key)
