import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from urllib.parse import urlsplit
from uuid import UUID, uuid5

from agent_research.agent.state import ResearchState, RunLimits, SearchHit, SearchStrategy
from agent_research.guardrails.tools import ToolDenied, authorize_page, authorize_tool
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.reliability.retry import RetryPolicy
from agent_research.research.interfaces import ContentExtractor, SearchProvider
from agent_research.research.schemas import Evidence, ResearchPlan, ResearchRequest, SearchResult, Source
from agent_research.research.schemas.planning import PlannedQuery
from agent_research.research.services.store import ResearchStore
from agent_research.tools.extraction.reader import ExtractionFailure
from agent_research.tools.search.normalize import clean_query, clean_url
from agent_research.tools.search.tavily import SearchFailure

from .quality import YEAR, named_years, normalized, passage_terms

INSTITUTIONAL_SUFFIXES = (".gov", ".mil", ".edu", ".gov.uk", ".ac.uk", ".gov.au", ".edu.au", ".gc.ca")
EXCERPT_SIZE = 500
LONG_EXCERPT_SIZE = 1200
# Two excerpts from each of the 30 pages a job may read, so an early round cannot use up a later one's share.
EXCERPT_CHARS = 30 * 2 * LONG_EXCERPT_SIZE
PAGES_TOGETHER = 5
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def institutional_host(host: str | None) -> bool:
    return bool(host and host.endswith(INSTITUTIONAL_SUFFIXES))


def other_script(title: str, question: str) -> bool:
    """Say whether a title is mostly in another script than the question, such as Japanese for an English one."""
    def foreign(text: str) -> float:
        letters = [char for char in text if char.isalpha()]
        return sum(ord(char) > 0x24F for char in letters) / len(letters) if letters else 0.0
    return foreign(question) < 0.2 <= foreign(title)


def matching_year_questions(text: str, years_by_question: dict[str, set[str]], source: Source) -> set[str]:
    if not years_by_question or not institutional_host(source.canonical_url.host):
        return set()
    years = named_years(text)
    # A matching year makes an excerpt eligible for review, even if another query found it.
    return {key for key, required in years_by_question.items() if required and required <= years}


def excerpt_starts(text: str, years: set[str], *, terms: set[str] | None = None) -> list[int]:
    starts = []
    missing = years.copy()
    if missing:
        for match in YEAR.finditer(text):
            if match[0] not in missing:
                continue
            start = max(0, match.start() - 175)
            year_ends: dict[str, int] = {}
            for anchor in YEAR.finditer(text, start, start + EXCERPT_SIZE):
                if anchor[0] in missing:
                    year_ends.setdefault(anchor[0], anchor.end())
            # Move back only if the window still contains every year it was about to cover.
            earliest = max(year_ends.values(), default=match.end()) - EXCERPT_SIZE
            boundaries = SENTENCE_BOUNDARY.finditer(text, max(0, earliest - 1), start)
            aligned = max((boundary.end() for boundary in boundaries), default=0 if earliest <= 0 else start)
            if aligned not in starts:
                starts.append(aligned)
            missing.difference_update(year_ends)
            if len(starts) == 2 or not missing:
                break
    if not years and terms and len(text) > 2 * EXCERPT_SIZE:
        def complete_sentences(start: int) -> list[str]:
            window = text[start:start + EXCERPT_SIZE]
            sentences = SENTENCE_BOUNDARY.split(window)
            if start + EXCERPT_SIZE < len(text) and not window.rstrip().endswith((".", "!", "?")):
                return sentences[:-1]
            return sentences

        def score(start: int, words: set[str]) -> tuple[int, int]:
            sentences = complete_sentences(start)
            first = sentences[0] if sentences else ""
            # Break ties near the start of the answer, so filler cannot clip its end.
            return len(words & passage_terms(" ".join(sentences))), len(words & passage_terms(first))

        boundaries = [boundary.end() for boundary in SENTENCE_BOUNDARY.finditer(text)]
        later = (start for start in boundaries if start >= EXCERPT_SIZE)
        best = max(later, key=lambda start: score(start, terms), default=EXCERPT_SIZE)
        if score(best, terms)[0] > score(EXCERPT_SIZE, terms)[0]:
            # A second passage earns its place by adding terms missing from both the opening and the result.
            known_terms = passage_terms(" ".join(complete_sentences(0) + complete_sentences(best)))
            remaining = terms - known_terms
            separate = (start for start in boundaries if abs(start - best) >= EXCERPT_SIZE)
            companion = max(separate, key=lambda start: score(start, remaining), default=0)
            if not score(companion, remaining)[0]:
                companion = 0
            return sorted((companion, best))
    for start in (0, EXCERPT_SIZE):
        if len(starts) == 2:
            break
        if start < len(text) and start not in starts:
            starts.append(start)
    return starts


def excerpt_text(text: str, start: int, next_start: int | None, *, long: bool) -> str:
    """Take one excerpt. A long one ends at a sentence and stops before the next excerpt."""
    if not long:
        return text[start:start + EXCERPT_SIZE].strip()
    end = min(start + LONG_EXCERPT_SIZE, len(text) if next_start is None else next_start)
    if end < len(text) and end != next_start:
        ends = [match.start() for match in SENTENCE_BOUNDARY.finditer(text, start + EXCERPT_SIZE, end)]
        end = ends[-1] if ends else end
    return text[start:end].strip()


# Shares of the job's time that must be left. The report still needs an evidence check, a draft, and a final check.
TIME_TO_REPORT = 1 / 2
TIME_FOR_ROUND = 7 / 12


class Retrieval:
    def __init__(self, store: ResearchStore, owner: UUID, job: UUID, search: SearchProvider,
                 extractor: ContentExtractor, limits: RunLimits, time_left: Callable[[], float],
                 retry: RetryPolicy | None = None, *, strategy: SearchStrategy | None = None,
                 review_sources: bool = False, long_excerpts: bool = False):
        self.store = store
        self.owner = owner
        self.job = job
        self.search = search
        self.extractor = extractor
        self.limits = limits
        self.time_left = time_left
        self.retry = retry
        self.strategy = strategy
        self.review_sources = review_sources
        self.long_excerpts = long_excerpts
        self.parallel_pages = False
        self.retry_count = 0
        self.search_count = 0
        self.extraction_count = 0
        self.rounds = 0
        self.successful_searches = 0
        self.successful_extractions = 0
        self.tried: set[str] = set()
        self.approved_pages: set[str] = set()
        self.content_by_url: dict[str, str] = {}
        self.source_by_content: dict[str, Source] = {}
        self.evidence_by_content: dict[str, list[Evidence]] = {}
        self.excerpt_chars_left = EXCERPT_CHARS

    def snapshot(self) -> dict:
        return {
            "search_count": self.search_count, "extraction_count": self.extraction_count,
            "rounds": self.rounds, "successful_searches": self.successful_searches, "retry_count": self.retry_count,
            "successful_extractions": self.successful_extractions,
            "tried": sorted(self.tried), "content_by_url": self.content_by_url,
            "approved_pages": sorted(self.approved_pages),
            "sources": {key: str(source.source_id) for key, source in self.source_by_content.items()},
            "evidence": {key: [item.model_dump(mode="json") for item in items]
                         for key, items in self.evidence_by_content.items()},
            "excerpt_chars_left": self.excerpt_chars_left,
        }

    def restore(self, state: dict) -> None:
        self.search_count = state["search_count"]
        self.extraction_count = state["extraction_count"]
        self.rounds = state["rounds"]
        self.successful_searches = state["successful_searches"]
        self.successful_extractions = state.get("successful_extractions", 0)
        self.retry_count = state["retry_count"]
        self.tried = set(state["tried"])
        self.approved_pages = set(state.get("approved_pages", []))
        self.content_by_url = dict(state["content_by_url"])
        source_ids = state["sources"]
        if source_ids:
            saved = {str(item.source_id): item for item in self.store.list_sources(self.owner, self.job)}
            self.source_by_content = {key: saved[source_id] for key, source_id in source_ids.items()}
        else:
            self.source_by_content.clear()
        self.evidence_by_content = {key: [Evidence.model_validate(item) for item in rows]
                                    for key, rows in state["evidence"].items()}
        self.excerpt_chars_left = state["excerpt_chars_left"]

    def has_time(self, share: float) -> bool:
        return self.time_left() > self.limits.seconds * share

    def find(self, state: ResearchState) -> dict:
        plan = ResearchPlan.model_validate(state["plan"])
        groups: dict[str, tuple[str, list[str]]] = {}
        hits: dict[str, SearchHit] = {}
        issues = list(state["issues"])
        queries = [PlannedQuery.model_validate(row) for row in state["queries"]] if "queries" in state else plan.search_queries
        if self.strategy == "broad":
            question = ResearchRequest.model_validate(state["request"]).query
            queries = [PlannedQuery(query=question, subquestion_id=item.id) for item in plan.sub_questions]
        for item in queries:
            query = clean_query(item.query)
            if query is None:
                issues.append("invalid_search_query")
                continue
            key = normalized(query)
            if key in self.tried:
                continue
            _, questions = groups.setdefault(key, (query, []))
            if item.subquestion_id not in questions:
                questions.append(item.subquestion_id)
        if not groups:
            return {"hits": [], "issues": issues + ["no_usable_query"]}

        available = max(0, self.limits.searches - self.search_count)
        if len(groups) > available:
            issues.append("search_limit")
        selected = list(groups.items())
        if self.review_sources:
            first_queries = []
            alternatives = []
            scheduled: set[str] = set()
            for entry in selected:
                questions = set(entry[1][1])
                if questions - scheduled:
                    first_queries.append(entry)
                    scheduled.update(questions)
                else:
                    alternatives.append(entry)
            selected = first_queries + alternatives
            if (self.rounds == 0 and self.strategy in {None, "targeted"} and available > 1
                    and ResearchRequest.model_validate(state["request"]).max_iterations > 1):
                # Reserve part of the search budget for gaps found by evidence review.
                available = (available + 1) // 2
        round_limit = self.search_count + available
        if available > 0:
            self.rounds += 1
        selected = selected[:available]
        batch = self._benchmark_batch([query for _, (query, _) in selected]) if self.strategy and selected else None
        for index, (key, (query, questions)) in enumerate(selected):
            if batch is None and self.search_count >= round_limit:
                issues.append("search_limit")
                break
            self.tried.add(key)
            try:
                results = self._search(query, limit=round_limit) if batch is None else batch[index]
                if isinstance(results, (SearchFailure, ProviderFailure)):
                    raise results
            except (SearchFailure, ProviderFailure) as error:
                issues.append(str(error))
                continue
            self.time_left()
            self.successful_searches += 1
            usable = []
            for item in results:
                result = SearchResult.model_validate(item)
                url = clean_url(str(result.url))
                if url is None:
                    issues.append("blocked_destination")
                    continue
                usable.append(result)
                self.approved_pages.add(url)
                hit = hits.setdefault(url, {"result": result.model_dump(mode="json"), "subquestion_ids": []})
                hit["subquestion_ids"] = sorted(set(hit["subquestion_ids"]).union(questions))
            for question in questions:
                self.store.record_search(self.owner, self.job, UUID(state["plan_id"]),
                                         PlannedQuery(query=query, subquestion_id=question), usable)
        if not self.successful_searches:
            issues.append("all_searches_failed")
        else:
            issues = [issue for issue in issues if issue != "all_searches_failed"]
            if not hits:
                issues.append("no_search_results")
            else:
                issues = [issue for issue in issues if issue != "no_search_results"]
        return {"hits": list(hits.values()), "issues": issues}

    def _benchmark_batch(self, queries: list[str]) -> list[list[SearchResult] | SearchFailure | ProviderFailure]:
        authorize_tool("search")
        self.time_left()
        # Reserve every call before dispatch. Merge and store results in plan order.
        self.search_count += len(queries)

        def search(query: str) -> list[SearchResult] | SearchFailure | ProviderFailure:
            remaining = self.time_left()
            try:
                bounded = getattr(self.search, "search_with_timeout", None)
                return bounded(query, timeout_seconds=remaining) if bounded else self.search.search(query)
            except (SearchFailure, ProviderFailure) as error:
                return error

        if len(queries) == 1:
            return [search(queries[0])]
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            pending = [pool.submit(copy_context().run, search, query) for query in queries]
            return [item.result() for item in pending]

    def _search(self, query: str, *, limit: int) -> list[SearchResult]:
        authorize_tool("search")
        before = self.search_count

        def send() -> list[SearchResult]:
            remaining = self.time_left()
            if self.search_count >= limit:
                raise SearchFailure("search_limit")
            self.search_count += 1
            self.retry_count += int(self.search_count - before > 1)
            bounded = getattr(self.search, "search_with_timeout", None)
            return bounded(query, timeout_seconds=remaining) if bounded else self.search.search(query)

        if self.retry is not None and before + 1 < limit:
            return self.retry.run(send, deadline=self.retry.clock() + self.time_left(), kind="search", provider="search")
        return send()

    def _extract(self, result: SearchResult) -> Source:
        before = self.extraction_count

        def fetch() -> Source:
            remaining = self.time_left()
            if self.extraction_count >= self.limits.pages:
                raise ExtractionFailure("page_limit")
            self.extraction_count += 1
            self.retry_count += int(self.extraction_count - before > 1)
            bounded = getattr(self.extractor, "extract_with_timeout", None)
            return bounded(result, timeout_seconds=remaining) if bounded else self.extractor.extract(result)

        if self.retry is not None and before + 1 < self.limits.pages:
            return self.retry.run(fetch, deadline=self.retry.clock() + self.time_left(), kind="page", provider="page")
        return fetch()

    def _extract_together(self, hits: list[SearchHit], limit: int) -> dict[str, Source | ExtractionFailure | ProviderFailure]:
        """Read the next few new pages at once. The page limit is charged before any read starts."""
        batch: dict[str, SearchResult] = {}
        for hit in hits:
            if len(batch) == min(PAGES_TOGETHER, limit - self.extraction_count):
                break
            result = SearchResult.model_validate(hit["result"])
            url = clean_url(str(result.url))
            if url is None or url in batch or url in self.content_by_url:
                continue
            try:
                authorize_page(result, self.approved_pages)
            except ToolDenied:
                continue
            batch[url] = result
        self.extraction_count += len(batch)
        rows = getattr(self.extractor, "extract_many")(list(batch.values()), timeout_seconds=self.time_left())
        return dict(zip(batch, rows))

    def read(self, state: ResearchState) -> dict:
        issues = list(state["issues"])
        changes: dict[str, set[str]] = {}
        hits = state["hits"]
        years_by_question: dict[str, set[str]] = {}
        terms_by_question: dict[str, set[str]] = {}
        if self.review_sources:
            question = str(state["request"].get("query", ""))
            hits = sorted(hits, key=lambda hit: (
                self.long_excerpts and other_script(str(hit["result"]["title"]), question),
                not institutional_host(urlsplit(str(hit["result"]["url"])).hostname)))
            plan = ResearchPlan.model_validate(state["plan"])
            years_by_question = {item.id: named_years(item.question) for item in plan.sub_questions}
            terms_by_question = {item.id: passage_terms(item.question) for item in plan.sub_questions}
            active_queries = (
                [PlannedQuery.model_validate(row) for row in state["queries"]]
                if "queries" in state else plan.search_queries
            )
            for query in active_queries:
                if query.subquestion_id in terms_by_question:
                    terms_by_question[query.subquestion_id].update(passage_terms(query.query))
        page_limit = self.limits.pages
        if self.parallel_pages and self.rounds == 1 and int(str(state["request"].get("max_iterations", 1))) > 1:
            # Fast reading would otherwise use every page at once and leave no second round.
            page_limit = max(1, page_limit * 2 // 3)
        ready: dict[str, Source | ExtractionFailure | ProviderFailure] = {}
        together = self.parallel_pages and hasattr(self.extractor, "extract_many")
        for position, hit in enumerate(hits):
            result = SearchResult.model_validate(hit["result"])
            try:
                authorize_page(result, self.approved_pages)
            except ToolDenied as error:
                issues.append(str(error))
                continue
            url = clean_url(str(result.url))
            if url is None:
                continue
            known = self.content_by_url.get(url)
            if known is not None:
                changes.setdefault(known, set()).update(hit["subquestion_ids"])
                continue
            if url not in ready and self.extraction_count >= self.limits.pages:
                issues.append("page_limit")
                continue
            if url not in ready and self.extraction_count >= page_limit:
                continue
            if url not in ready and not self.has_time(TIME_TO_REPORT):
                # Only skip pages at the end, so saved calls keep their positions after a restart.
                if "time_limit" not in issues:
                    issues.append("time_limit")
                continue
            if together and url not in ready:
                ready.update(self._extract_together(hits[position:], page_limit))
            try:
                found = ready.pop(url, None)
                if self.retry and isinstance(found, ProviderFailure) and found.code == FailureCode.TEMPORARY and (
                        self.extraction_count < page_limit and self.has_time(TIME_TO_REPORT)):
                    self.extraction_count += 1
                    self.retry_count += 1
                    found = self.extractor.extract(result)
                if isinstance(found, Exception):
                    raise found
                source = found or self._extract(result)
            except (ExtractionFailure, ProviderFailure) as error:
                issues.append(str(error))
                continue
            self.time_left()
            source = Source.model_validate(source)
            if source.extraction_status != "success" or not source.content_hash:
                issues.append("no_page_text")
                continue
            self.successful_extractions += 1
            content_key = self.content_by_url.setdefault(str(source.canonical_url), source.content_hash)
            self.content_by_url[url] = content_key
            self.source_by_content.setdefault(content_key, source)
            changes.setdefault(content_key, set()).update(hit["subquestion_ids"])

        return {"evidence": self._save_excerpts(state, changes, years_by_question, terms_by_question), "issues": issues}

    def add_source(self, state: ResearchState, source: Source, subquestion_id: str, question: str) -> list[dict]:
        """Save excerpts from an internal document or a calculation beside the web evidence."""
        key = str(source.canonical_url)
        self.source_by_content.setdefault(key, source)
        return self._save_excerpts(state, {key: {subquestion_id}}, {}, {subquestion_id: passage_terms(question)})

    def _save_excerpts(self, state: ResearchState, changes: dict[str, set[str]],
                       years_by_question: dict[str, set[str]], terms_by_question: dict[str, set[str]]) -> list[dict]:
        plan_id = UUID(state["plan_id"])
        sources = []
        new_evidence = []
        updates = []
        for key, questions in changes.items():
            source = self.source_by_content[key]
            if key in self.evidence_by_content:
                for item in self.evidence_by_content[key]:
                    matches = matching_year_questions(item.content, years_by_question, source)
                    combined = sorted(set(item.associated_subquestion_ids) | questions | matches)
                    if combined != item.associated_subquestion_ids:
                        item.associated_subquestion_ids = combined
                        updates.append(item)
                continue
            sources.append(source)
            excerpts: list[Evidence] = []
            text = source.extracted_content or ""
            years = set().union(*(years_by_question.get(question, set()) for question in questions))
            if not years and self.review_sources and institutional_host(source.canonical_url.host):
                years = set().union(*years_by_question.values())
            terms = set().union(*(terms_by_question.get(question, set()) for question in questions))
            starts = excerpt_starts(text, years, terms=terms)
            for start in starts:
                following = min((other for other in starts if other > start), default=None)
                # Year rules were written for short excerpts, so those questions keep them.
                excerpt = excerpt_text(text, start, following, long=self.long_excerpts and not years)
                excerpt = excerpt[:self.excerpt_chars_left].strip()
                if excerpt:
                    matches = matching_year_questions(excerpt, years_by_question, source)
                    # A repeated step must produce the same IDs as the rows it already saved.
                    excerpts.append(Evidence(evidence_id=uuid5(source.source_id, str(start)),
                                             source_id=source.source_id, content=excerpt,
                                             associated_subquestion_ids=sorted(questions | matches)))
                    self.excerpt_chars_left -= len(excerpt)
            self.evidence_by_content[key] = excerpts
            new_evidence.extend(excerpts)
        if sources:
            self.store.save_evidence(self.owner, self.job, plan_id, sources, new_evidence)
        if updates:
            self.store.update_evidence(self.owner, self.job, plan_id, updates)
        return [item.model_dump(mode="json") for excerpts in self.evidence_by_content.values() for item in excerpts]
