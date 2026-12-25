"""Reading pages together must keep each page under the same saved key after a restart."""

from datetime import datetime, timezone
from threading import Barrier, get_ident
from types import SimpleNamespace

import pytest

from agent_research.reliability.effects import ReplayExtractor, RunEffects
from agent_research.reliability.errors import FailureCode, ProviderFailure
from agent_research.research.schemas import SearchResult, Source
from agent_research.tools.extraction.reader import ExtractionFailure


class Journal:
    def __init__(self):
        self.saved, self.threads, self.stop_after = {}, set(), None

    def renew(self, claim, *, lease, stage):
        self.threads.add(get_ident())
        return True

    def read_step(self, claim, key):
        self.threads.add(get_ident())
        return self.saved.get(key)

    def save_step(self, claim, key, result):
        self.threads.add(get_ident())
        if self.stop_after is not None and len(self.saved) >= self.stop_after:
            raise RuntimeError("worker stopped")
        self.saved[key] = result


def pages(count):
    return [SearchResult(title=f"Page {number}", url=f"https://rail.example/{number}", snippet="x", provider="test",
                         retrieved_at=datetime.now(timezone.utc)) for number in range(count)]


class Pages:
    def __init__(self, together=1):
        self.barrier, self.read = Barrier(together, timeout=5), []

    def extract_with_timeout(self, result, *, timeout_seconds):
        self.barrier.wait()
        url = str(result.url)
        self.read.append(url)
        if url.endswith("1"):
            raise ExtractionFailure("no_page_text")
        if url.endswith("2"):
            raise ProviderFailure(FailureCode.TIMEOUT, operation="page", provider="http")
        return Source(canonical_url=url, title=result.title, extraction_status="success",
                      retrieval_timestamp=datetime.now(timezone.utc), extracted_content=url, content_hash=url)


def start(journal, reader):
    effects = RunEffects(journal, SimpleNamespace())
    effects.begin_node("extract", 2)
    return ReplayExtractor(effects, reader)


def test_pages_are_read_together_and_kept_in_order():
    journal, reader = Journal(), Pages(together=4)
    found = start(journal, reader).extract_many(pages(4), timeout_seconds=5)
    assert [getattr(row, "title", str(row)) for row in found] == ["Page 0", "no_page_text", str(found[2]), "Page 3"]
    assert isinstance(found[2], ProviderFailure) and found[2].code == FailureCode.TIMEOUT
    assert list(journal.saved) == [f"2:extract:page:{number}" for number in range(1, 5)]
    assert journal.threads == {get_ident()}


def test_a_restart_reads_only_the_unsaved_pages_under_the_same_keys():
    journal = Journal()
    journal.stop_after = 2
    with pytest.raises(RuntimeError):
        start(journal, Pages()).extract_many(pages(4), timeout_seconds=5)
    journal.stop_after, again = None, Pages()
    found = start(journal, again).extract_many(pages(4), timeout_seconds=5)
    assert sorted(again.read) == ["https://rail.example/2", "https://rail.example/3"]
    assert found[0].title == "Page 0" and found[3].title == "Page 3" and str(found[1]) == "no_page_text"


def test_an_unexpected_error_is_not_saved_as_a_result():
    class Broken(Pages):
        def extract_with_timeout(self, result, *, timeout_seconds):
            raise ZeroDivisionError

    journal = Journal()
    with pytest.raises(ZeroDivisionError):
        start(journal, Broken()).extract_many(pages(2), timeout_seconds=5)
    assert journal.saved == {}


@pytest.mark.parametrize(("parallel", "limit", "batches"), [(True, 30, [5, 2]), (True, 6, [5, 1]), (False, 30, [])])
def test_a_job_reads_five_pages_at_a_time_within_its_limit(parallel, limit, batches):
    from agent_research.agent.nodes.retrieve import Retrieval

    class Reader(Pages):
        sizes: list = []

        def extract_many(self, results, *, timeout_seconds):
            self.sizes = [*self.sizes, len(results)]
            return [self.one(result) for result in results]

        def one(self, result):
            try:
                return self.extract_with_timeout(result, timeout_seconds=1)
            except (ExtractionFailure, ProviderFailure) as error:
                return error

    reader = Reader()
    store = SimpleNamespace(save_evidence=lambda *args: None)
    retrieval = Retrieval(store, None, None, None, reader, SimpleNamespace(pages=limit, seconds=180), lambda: 180.0,
                          long_excerpts=True)
    retrieval.parallel_pages = parallel
    results = pages(7)
    retrieval.approved_pages = {str(row.url) for row in results}
    state = {"issues": [], "plan_id": "00000000-0000-0000-0000-000000000001",
             "hits": [{"result": row.model_dump(mode="json"), "subquestion_ids": ["q1"]} for row in results]}
    output = retrieval.read(state)
    assert reader.sizes == batches
    assert retrieval.extraction_count == min(7, limit)
    assert retrieval.successful_extractions == min(7, limit) - 2
    assert "no_page_text" in output["issues"] and ("page_limit" in output["issues"]) is (limit < 7)


@pytest.mark.parametrize(("rounds", "allowed", "read"), [(1, 3, 6), (2, 3, 7), (1, 1, 7)])
def test_the_first_round_leaves_pages_for_the_next(rounds, allowed, read):
    from agent_research.agent.nodes.retrieve import Retrieval

    class Reader:
        def extract_many(self, results, *, timeout_seconds):
            return [ExtractionFailure("no_page_text") for _ in results]

    retrieval = Retrieval(SimpleNamespace(), None, None, None, Reader(), SimpleNamespace(pages=9, seconds=180),
                          lambda: 180.0, long_excerpts=True)
    retrieval.parallel_pages, retrieval.rounds = True, rounds
    results = pages(7)
    retrieval.approved_pages = {str(row.url) for row in results}
    output = retrieval.read({
        "issues": [], "plan_id": "00000000-0000-0000-0000-000000000001",
        "request": {"query": "Rail?", "max_iterations": allowed},
        "hits": [{"result": row.model_dump(mode="json"), "subquestion_ids": ["q1"]} for row in results]})
    assert retrieval.extraction_count == read and "page_limit" not in output["issues"]
