"""A lazy checker and a careless writer must not empty the report, and the reader gets pages to open."""

import json
from datetime import datetime, timezone
from uuid import UUID

import pytest

from agent_research.agent.nodes.reporting import ReportDraft, repair_ids
from agent_research.api.routes.research import _report_links
from agent_research.llm.openai import OpenAIModelProvider
from agent_research.research.repositories.research import InvalidResearchLinks
from agent_research.research.schemas import Source
from agent_research.research.services.run import run_research
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]
from test_time_for_report import SlowWorld


class CarelessWorld(SlowWorld):
    """Miscopy an ID, review only the first claims of a long list, and skip one review the first time."""

    def __init__(self, *, model_seconds=0, reading=True):
        super().__init__(pages=3, page_seconds=0, model_seconds=model_seconds)
        self.reading, self.groups, self.skipped = reading, [], False

    def invoke_structured(self, task, schema):
        data, usage = super().invoke_structured(task, schema) if schema.__name__ != "ReadingList" else (None, None)
        payload = json.loads(task)
        if schema.__name__ == "ReportDraft":
            rows = payload["evidence"]
            findings = [{"statement": f"Point {number}. {rows[number % len(rows)]['content']}", "confidence": 0.9,
                         "evidence_ids": [rows[number % len(rows)]["evidence_id"]], "part": "detail",
                         "subquestion_id": "q1"} for number in range(14)]
            wrong = findings[3]["evidence_ids"][0]
            findings[3]["evidence_ids"] = [wrong[:2] + ("0" if wrong[2] != "0" else "1") + wrong[3:]]
            data = {"findings": findings}
        elif schema.__name__ == "ReadingList":
            if not self.reading:
                raise RuntimeError("no reading list")
            _, usage = self.fixed.invoke_structured('{"evidence": [], "sources": {}}', _review_schema())
            data = {"items": [{"source": 1, "summary": "A notice about rail service."},
                              {"source": 2, "summary": "Made up."},
                              {"source": 3, "summary": "See https://bad.example for more."},
                              {"source": 99, "summary": "No such page."},
                              {"source": 1, "summary": "The same page again."}]}
        elif schema.__name__ == "ClaimReviews":
            claims = payload["claims"]
            self.groups.append([claim["statement"] for claim in claims])
            reviews = data["reviews"][:6]
            for review, claim in zip(reviews, claims):
                review["index"] = claim["index"]
                if claim["statement"] == "Made up.":
                    review["verdict"] = "unsupported"
            if not self.skipped and len(reviews) > 1 and claims[0]["statement"].startswith("Point"):
                self.skipped = True
                reviews.pop()
            data = {"reviews": reviews}
        return data, usage


def _review_schema():
    from agent_research.agent.nodes.quality import EvidenceReview
    return EvidenceReview


def finish(world, owned_store, **options):
    _, store, owner, job = owned_store
    model = OpenAIModelProvider(client=world)
    result = run_research(owner, job, store=store, model=model, search=world, extractor=world, quality_review=model,
                          clock=lambda: world.now, **options)
    assert result.report is not None, result.issues
    return result, store.read_report(owner, job, result.report.version).data


def test_every_finding_is_checked_and_kept(owned_store):
    world = CarelessWorld()
    result, report = finish(world, owned_store)
    assert sorted({row.statement.split(".")[0] for row in report.key_findings}, key=lambda text: int(text[6:])) == [
        f"Point {number}" for number in range(14)]
    assert max(map(len, world.groups)) <= 8
    assert "unsupported_claim" not in result.issues


def test_reading_list_has_checked_summaries_and_links(owned_store):
    _, store, owner, job = owned_store
    _, report = finish(CarelessWorld(), owned_store)
    assert [row.summary for row in report.reading] == ["A notice about rail service.", None, None]
    links = _report_links(store, owner, job, report, store.list_sources(owner, job))
    assert [row["source_id"] for row in links["reading_sources"]] == [str(row.source_id) for row in report.reading]
    assert all(row["canonical_url"].startswith("https://rail.example/") for row in links["reading_sources"])
    assert "bad.example" not in report.model_dump_json()


def test_a_failed_reading_list_keeps_the_report(owned_store):
    _, report = finish(CarelessWorld(reading=False), owned_store)
    assert report.reading == [] and len(report.key_findings) == 14


def test_a_slow_model_still_saves_a_report(owned_store):
    world = CarelessWorld(model_seconds=20)
    _, report = finish(world, owned_store)
    assert report.key_findings and world.now < 180


def test_a_reading_source_must_belong_to_the_job(owned_store):
    _, store, owner, job = owned_store
    _, report = finish(CarelessWorld(), owned_store)
    stranger = report.model_copy(update={"reading": [report.reading[0].model_copy(update={"source_id": UUID(int=5)})]})
    with store.sessions.begin() as session:
        from agent_research.research.repositories.research import ResearchRepository
        with pytest.raises(InvalidResearchLinks):
            ResearchRepository(session, owner, job).check_report(stranger)


def test_only_a_near_miss_is_repaired():
    known = [UUID("47317a1d-7a28-5e50-826e-441417347ee0"), UUID("f106c6ef-048f-50b0-aef2-af0f22f2f8de")]
    def cited(key):
        draft = ReportDraft.model_validate({"findings": [
            {"statement": "It costs $5.", "confidence": 0.9, "evidence_ids": [key]}]})
        return repair_ids(draft, known).findings[0].evidence_ids[0]
    assert cited("47181a1d-7a28-5e50-826e-441417347ee0") == known[0]
    assert cited("36b8da04-8b2e-436e-ab7b-452778b4bb45") == UUID("36b8da04-8b2e-436e-ab7b-452778b4bb45")
    twins = [UUID(int=1), UUID(int=2)]
    draft = ReportDraft.model_validate({"findings": [
        {"statement": "It costs $5.", "confidence": 0.9, "evidence_ids": [str(UUID(int=3))]}]})
    assert repair_ids(draft, twins) == draft


class MixedLanguages(SlowWorld):
    def __init__(self):
        super().__init__(pages=2, page_seconds=0, model_seconds=0)
        self.titles = []

    def search(self, query):
        rows = super().search(query)
        return [row.model_copy(update={"title": "鉄道のお知らせ" if number == 0 else "Rail notice"})
                for number, row in enumerate(rows)]

    def extract(self, result):
        self.titles.append(result.title)
        return Source.model_validate(super().extract(result).model_dump() | {"retrieval_timestamp": datetime.now(timezone.utc)})


def test_pages_in_the_language_of_the_question_come_first(owned_store):
    world = MixedLanguages()
    finish(world, owned_store)
    first = world.titles[:world.titles.index("鉄道のお知らせ")]
    assert first and world.titles[0] == "Rail notice"


class MixedNumbers(CarelessWorld):
    """Cite another claim's sentence once, and write one summary in the wrong language."""

    mixed = False

    def invoke_structured(self, task, schema):
        data, usage = super().invoke_structured(task, schema)
        payload = json.loads(task)
        if schema.__name__ == "ReadingList":
            data["items"][0] |= {"summary": "鉄道のお知らせです。", "title": "An extra field"}
        if schema.__name__ == "ClaimReviews" and payload["claims"][0]["statement"].startswith("Point"):
            for review, claim in zip(data["reviews"], payload["claims"]):
                review.pop("citations", None)
                review["citation_choices"] = [claim["citation_options"][0]["choice"]]
            if not self.mixed:
                self.mixed = True
                data["reviews"][0]["citation_choices"] = data["reviews"][1]["citation_choices"]
        return data, usage


def test_a_mixed_up_sentence_number_gets_a_second_look(owned_store):
    _, report = finish(MixedNumbers(), owned_store)
    assert len(report.key_findings) == 14


def test_a_summary_in_another_script_is_left_out(owned_store):
    _, report = finish(MixedNumbers(), owned_store)
    assert report.reading and all(row.summary is None for row in report.reading)


class PaperPlan(CarelessWorld):
    def invoke_structured(self, task, schema):
        data, usage = super().invoke_structured(task, schema)
        if schema.__name__ == "ResearchPlan":
            plan = data if isinstance(data, dict) else data.model_dump(mode="json")
            data = {**plan, "paper_query": {"subquestion_id": "q1", "query": "service interruption notices"}}
        return data, usage


def test_papers_are_searched_for_and_the_plan_keeps_its_form(owned_store):
    world = PaperPlan()
    finish(world, owned_store)
    assert "service interruption notices research paper arXiv" in world.searches


@pytest.mark.parametrize("value", [None, "text", {"query": ""}, {"subquestion_id": "gone", "query": "x"}])
def test_an_unusable_paper_query_does_not_stop_the_plan(value):
    from agent_research.research.schemas import ResearchPlan
    plan = ResearchPlan.model_validate({"objective": "Check", "sub_questions": [{"id": "q1", "question": "What?"}],
                                        "search_queries": [], "paper_query": value})
    assert plan.paper_query is None and "paper_query" not in plan.model_dump(mode="json")


class Disputing(CarelessWorld):
    """Report a dispute between the first two pages."""

    def __init__(self, first, second):
        super().__init__()
        self.sides = first, second

    def extract(self, result):
        source = super().extract(result)
        self.page = getattr(self, "page", 0) + 1
        if self.page <= 2:
            source.extracted_content = f"{self.sides[self.page - 1]} {source.extracted_content}"
        return source

    def invoke_structured(self, task, schema):
        data, usage = super().invoke_structured(task, schema)
        if schema.__name__ == "EvidenceReview":
            rows = json.loads(task)["evidence"]
            views = [{"evidence_id": next(row["evidence_id"] for row in rows if quote in row["content"]), "quote": quote}
                     for quote in self.sides]
            for number, row in enumerate(data["assessments"]):
                row |= {"relevance": "direct", "credibility": "firsthand", "origin": f"Publisher {number}"}
            data["conflicts"] = [{"subquestion_id": "q1", "viewpoints": views}]
        return data, usage


@pytest.mark.parametrize(("first", "second", "disputed"), [
    ("Quality should stay the same for most tasks.", "Skip it when you are about to leave.", False),
    ("Rail service resumed at six.", "Rail service resumed at nine.", True),
])
def test_only_quotes_about_the_same_thing_hold_back_findings(owned_store, first, second, disputed):
    _, report = finish(Disputing(first, second), owned_store)
    assert len(report.disagreements[0].viewpoints) == 2
    assert (len(report.key_findings) < 14) is disputed


class ForeignPage(CarelessWorld):
    offered = ()

    def extract(self, result):
        source = super().extract(result)
        if str(result.url).endswith("0"):
            source.extracted_content = "鉄道のお知らせです。運転を再開しました。" * 20
        return source

    def invoke_structured(self, task, schema):
        if schema.__name__ == "ReadingList":
            self.offered = [row["text"] for row in json.loads(task)["pages"]]
        return super().invoke_structured(task, schema)


def test_the_reading_list_offers_only_pages_the_reader_can_read(owned_store):
    world = ForeignPage()
    world.pages = 4
    finish(world, owned_store)
    assert len(world.offered) >= 3 and not any("鉄道" in text for text in world.offered)


class Paris(CarelessWorld):
    """Answer an English question with a French summary."""

    prompt = ""

    def invoke_structured(self, task, schema):
        data, usage = super().invoke_structured(task, schema)
        if schema.__name__ == "ReadingList":
            self.prompt = task
            data["items"][0]["summary"] = "Cette page explique que le service a repris et que les trains roulent."
        return data, usage


def test_an_english_question_gets_only_english_summaries(owned_store):
    world = Paris()
    _, report = finish(world, owned_store)
    assert "Write every summary in English" in world.prompt
    assert report.reading and all(row.summary is None for row in report.reading)


def test_the_paper_search_goes_first(owned_store):
    world = PaperPlan()
    finish(world, owned_store)
    assert world.searches[0] == "service interruption notices research paper arXiv"


@pytest.mark.parametrize(("text", "english"), [
    ("Does using /compact in Claude Code lower cost without hurting quality?", True),
    ("A notice about rail service.", True),
    ("Cette page explique que le service a repris et que les trains roulent.", False),
    ("Der Artikel vergleicht die Kosten und die Qualität.", False),
    ("La page propose un calculateur de coût pour la compaction dans Claude Code.", False),
    ("Compara los costes de la herramienta en sesiones largas.", False),
])
def test_english_is_recognized(text, english):
    from agent_research.agent.nodes.reporting import is_english
    assert is_english(text) is english
