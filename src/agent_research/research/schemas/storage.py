from uuid import UUID

from .common import ResearchData, Timestamp
from .evidence import ResearchReport, SearchResult
from .planning import PlannedQuery, ResearchPlan, ResearchRequest
from .usage import ExecutionMetadata


class StoredJob(ResearchData):
    id: UUID
    owner_id: UUID
    status: str
    created_at: Timestamp
    updated_at: Timestamp
    request: ResearchRequest | None
    request_version: int | None
    execution: ExecutionMetadata | None


class StoredPlan(ResearchData):
    id: UUID
    version: int
    data: ResearchPlan


class StoredSearch(ResearchData):
    id: UUID
    query: PlannedQuery
    results: list[SearchResult]


class StoredReport(ResearchData):
    id: UUID
    version: int
    format_version: int
    data: ResearchReport
