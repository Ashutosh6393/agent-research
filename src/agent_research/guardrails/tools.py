from collections.abc import Iterable

from agent_research.research.schemas import SearchResult
from agent_research.research.schemas.documents import DocumentInfo
from agent_research.tools.search.normalize import clean_url

ALLOWED_TOOLS = frozenset({"search", "read_page", "read_document", "calculate"})


class ToolDenied(ValueError):
    pass


def authorize_tool(tool: str) -> None:
    if tool not in ALLOWED_TOOLS:
        raise ToolDenied("tool_not_allowed")


def authorize_page(result: SearchResult, candidates: Iterable[SearchResult | str]) -> None:
    authorize_tool("read_page")
    url = clean_url(str(result.url))
    if url is None:
        raise ToolDenied("blocked_destination")
    if not any(url == clean_url(str(item.url) if isinstance(item, SearchResult) else item) for item in candidates):
        raise ToolDenied("page_not_in_search")


def authorize_document(document_id: str, allowed: Iterable[DocumentInfo]) -> None:
    authorize_tool("read_document")
    # A missing document and a private one look the same to the caller.
    if document_id not in {item.document_id for item in allowed}:
        raise ToolDenied("document_not_available")
