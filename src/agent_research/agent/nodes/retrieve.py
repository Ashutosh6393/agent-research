from collections.abc import Callable
from uuid import UUID

from agent_research.agent.state import ResearchState, RunLimits, SearchHit
from agent_research.research.interfaces import ContentExtractor, SearchProvider
from agent_research.research.schemas import Evidence, ResearchPlan, SearchResult, Source
from agent_research.research.schemas.planning import PlannedQuery
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import ExtractionFailure
from agent_research.tools.search.normalize import clean_query, clean_url
from agent_research.tools.search.tavily import SearchFailure

class Retrieval:
    def __init__(self, store: ResearchStore, owner: UUID, job: UUID, search: SearchProvider,
                 extractor: ContentExtractor, limits: RunLimits, time_left: Callable[[], float]):
        self.store = store
        self.owner = owner
        self.job = job
        self.search = search
        self.extractor = extractor
        self.limits = limits
        self.time_left = time_left
        self.search_count = 0
        self.extraction_count = 0

    def find(self, state: ResearchState) -> dict:
        plan = ResearchPlan.model_validate(state["plan"])
        groups: dict[str, list[str]] = {}
        hits: dict[str, SearchHit] = {}
        issues = list(state["issues"])
        for item in plan.search_queries:
            query = clean_query(item.query)
            if query is None:
                issues.append("invalid_search_query")
                continue
            questions = groups.setdefault(query, [])
            if item.subquestion_id not in questions:
                questions.append(item.subquestion_id)
        if not groups:
            return {"hits": [], "issues": issues + ["no_usable_query"]}

        if len(groups) > self.limits.searches:
            issues.append("search_limit")
        successful = 0
        for query, questions in list(groups.items())[:self.limits.searches]:
            remaining = self.time_left()
            self.search_count += 1
            try:
                bounded = getattr(self.search, "search_with_timeout", None)
                results = bounded(query, timeout_seconds=remaining) if bounded else self.search.search(query)
            except SearchFailure as error:
                issues.append(str(error))
                continue
            self.time_left()
            successful += 1
            usable = []
            for item in results:
                result = SearchResult.model_validate(item)
                url = clean_url(str(result.url))
                if url is None:
                    issues.append("blocked_destination")
                    continue
                usable.append(result)
                hit = hits.setdefault(url, {"result": result.model_dump(mode="json"), "subquestion_ids": []})
                hit["subquestion_ids"] = sorted(set(hit["subquestion_ids"]).union(questions))
            for question in questions:
                self.store.record_search(self.owner, self.job, UUID(state["plan_id"]),
                                         PlannedQuery(query=query, subquestion_id=question), usable)
        if not successful:
            issues.append("all_searches_failed")
        elif not hits:
            issues.append("no_search_results")
        return {"hits": list(hits.values()), "issues": issues}

    def read(self, state: ResearchState) -> dict:
        issues = list(state["issues"])
        pages: dict[str, tuple[Source, set[str]]] = {}
        content_by_url: dict[str, str] = {}
        hits = state["hits"]
        if len(hits) > self.limits.pages:
            issues.append("page_limit")
        for hit in hits[:self.limits.pages]:
            remaining = self.time_left()
            self.extraction_count += 1
            result = SearchResult.model_validate(hit["result"])
            try:
                bounded = getattr(self.extractor, "extract_with_timeout", None)
                source = bounded(result, timeout_seconds=remaining) if bounded else self.extractor.extract(result)
            except ExtractionFailure as error:
                issues.append(str(error))
                continue
            self.time_left()
            source = Source.model_validate(source)
            if source.extraction_status != "success" or not source.content_hash:
                issues.append("no_page_text")
                continue
            content_key = content_by_url.setdefault(str(source.canonical_url), source.content_hash)
            if content_key not in pages:
                pages[content_key] = (source, set())
            pages[content_key][1].update(hit["subquestion_ids"])

        sources = []
        evidence = []
        remaining_chars = 12_000
        for source, questions in pages.values():
            sources.append(source)
            text = source.extracted_content or ""
            for start in range(0, min(1000, len(text)), 500):
                size = min(500, remaining_chars)
                excerpt = text[start:start + size].strip()
                if excerpt:
                    evidence.append(Evidence(source_id=source.source_id, content=excerpt,
                                             associated_subquestion_ids=sorted(questions)))
                    remaining_chars -= len(excerpt)
        self.store.save_evidence(self.owner, self.job, UUID(state["plan_id"]), sources, evidence)
        return {"evidence": [item.model_dump(mode="json") for item in evidence], "issues": issues}
