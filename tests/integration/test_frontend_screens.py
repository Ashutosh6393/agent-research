"""Drive the real screens against the real API and test database."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agent_research.frontend import session  # noqa: E402
from agent_research.workers.postgres import PostgresResearchWorker  # noqa: E402
from test_pipeline_run import local_providers, owned_store as owned_store  # type: ignore[missing-import] # noqa: E402
from test_question_routing import CLEAR, question_api  # type: ignore[missing-import] # noqa: E402
from test_report_approval import PRICE, SHORT, Desk  # type: ignore[missing-import] # noqa: E402

APP = Path(session.__file__).with_name("app.py")


@pytest.fixture
def signed_in(monkeypatch):
    caller = {"token": "owner", "http": None}
    monkeypatch.setattr(session, "access_token", lambda: caller["token"])
    monkeypatch.setattr(session, "user_name", lambda: "Local Researcher")
    monkeypatch.setattr(session, "http_client", lambda: caller["http"])
    return caller


def open_app(page=None, **params):
    app = AppTest.from_file(str(APP), default_timeout=60)
    for name, value in params.items():
        app.query_params[name] = value
    app.run()
    if page:
        app.switch_page(f"views/{page}.py").run()
    assert not app.exception, app.exception
    return app


def shown(app):
    parts = [*app.title, *app.header, *app.subheader, *app.text, *app.markdown, *app.caption, *app.error, *app.warning,
             *app.info, *app.success]
    return "\n".join(str(item.value) for item in parts)


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception, app.exception
    return app


def ask(app, question="When did rail service stop?"):
    app.text_area(key="question").set_value(question)
    return press(app, "Start research")


@pytest.fixture
def desk(owned_store, signed_in):
    made = Desk(owned_store, [[PRICE], [SHORT]])
    signed_in["http"] = made.api
    return made


def finish(owned_store):
    model, search, extractor = local_providers()
    worker = PostgresResearchWorker(owned_store[1], model=model, search=search, extractor=extractor)
    while worker.run_once():
        pass


def test_signed_out_visitor_sees_only_the_sign_in_button(signed_in):
    signed_in["token"] = None
    app = open_app()
    assert [button.label for button in app.button] == ["Sign in"] and not app.text_area


def test_expired_sign_in_asks_the_person_to_sign_in_again(desk, signed_in):
    signed_in["token"] = "expired"
    app = open_app()
    assert "Sign in again" in shown(app) and not app.text_area


def test_question_becomes_one_job_that_ends_in_a_cited_report(owned_store, desk):
    app = ask(open_app())
    jobs = desk.api.get("/api/v1/research", headers={"Authorization": "Bearer owner"}).json()["items"]
    mine = next(row for row in jobs if row["query"] == "When did rail service stop?")
    assert app.query_params["job"] in (mine["job_id"], [mine["job_id"]])
    finish(owned_store)
    page = open_app("job", job=mine["job_id"])
    report = desk.api.get(f"/api/v1/research/{mine['job_id']}/report", headers={"Authorization": "Bearer owner"}).json()
    assert report["report"]["data"]["key_findings"][0]["statement"] in shown(page)
    assert "rail.example" in shown(page)


def test_retry_after_a_lost_reply_keeps_one_job(desk, signed_in, monkeypatch):
    import httpx

    app = open_app()
    send = desk.api.post
    keys = []

    def lost(url, **options):
        keys.append(options["headers"]["Idempotency-Key"])
        reply = send(url, **options)
        if len(keys) == 1:
            raise httpx.ReadTimeout("lost")
        return reply

    monkeypatch.setattr(desk.api, "post", lost)
    ask(app)
    assert app.error and app.text_area(key="question").value == "When did rail service stop?"
    press(app, "Start research")
    assert len(keys) == 2 and keys[0] == keys[1]
    jobs = desk.api.get("/api/v1/research", headers={"Authorization": "Bearer owner"}).json()["items"]
    assert sum(row["query"] == "When did rail service stop?" for row in jobs) == 1


def test_direct_answer_is_shown_without_a_job(owned_store, signed_in):
    signed_in["http"], *_ = api_parts(question_api(owned_store[1], owned_store[2]))
    signed_in["token"] = "owner"
    app = ask(open_app(), "What is a leap year?")
    assert CLEAR["answer"] in shown(app) and "job" not in app.query_params


def api_parts(value):
    return value if isinstance(value, tuple) else (value,)


def test_job_list_shows_only_own_questions_and_filters(desk, signed_in):
    desk.submit(key="mine")
    assert "How many" in shown(open_app("jobs")) or desk.get().json()["query"][:20] in shown(open_app("jobs"))
    signed_in["token"] = "stranger"
    assert "No research yet" in shown(open_app("jobs"))
    assert "not found" in shown(open_app("job", job=desk.job)).lower()


def test_owner_approves_the_draft_on_screen(desk):
    desk.submit(require_approval=True)
    desk.work()
    page = open_app("job", job=desk.job)
    assert PRICE in shown(page)
    page.radio(key="decision").set_value("approve")
    press(page, "Send decision")
    assert desk.status() in {"completed", "partial"} and "approved" in shown(page).lower()


def test_edits_need_notes_and_then_start_again(desk):
    desk.submit(require_approval=True)
    desk.work()
    page = open_app("job", job=desk.job)
    page.radio(key="decision").set_value("request_edits")
    press(page, "Send decision")
    assert desk.status() == "awaiting_approval" and "Say what to change" in shown(page)
    page.text_area(key="notes").set_value("Shorter please")
    press(page, "Send decision")
    assert desk.status() == "running"
    desk.work()
    assert SHORT in shown(open_app("job", job=desk.job))


def test_decision_applies_only_to_the_draft_that_was_on_screen(desk):
    desk.submit(require_approval=True)
    desk.work()
    page = open_app("job", job=desk.job)
    desk.decide("request_edits", notes="Shorter")
    desk.work()
    page.radio(key="decision").set_value("approve")
    press(page, "Send decision")
    assert desk.status() == "awaiting_approval" and "latest draft" in shown(page)


def test_rejected_draft_is_not_published(desk):
    desk.submit(require_approval=True)
    desk.work()
    page = open_app("job", job=desk.job)
    page.radio(key="decision").set_value("reject")
    press(page, "Send decision")
    assert desk.status() == "rejected" and PRICE not in shown(page)


def test_queued_job_can_be_canceled(desk):
    desk.submit()
    page = press(open_app("job", job=desk.job), "Cancel this job")
    assert "Cancel requested" in shown(page)
    desk.work()
    assert desk.status() == "canceled"
    assert "canceled" in shown(open_app("job", job=desk.job)).lower()


@pytest.mark.parametrize("job", ["", "nonsense", "../admin/overview", "00000000-0000-0000-0000-00000000000f"])
def test_bad_job_links_show_a_plain_message(desk, job):
    assert "not found" in shown(open_app("job", job=job)).lower()


def test_admin_page_is_for_admins_only(desk):
    assert "Only an admin" in shown(open_app("admin"))
    desk.app.state.is_admin = lambda token: token == "owner"
    desk.submit()
    page = open_app("admin")
    values = {item.label: item.value for item in page.metric}
    assert values["Waiting to start"] == "1" and values["Known cost"] == "$0"


def test_demo_says_its_answers_are_samples(desk, monkeypatch):
    assert "Sample answers" not in shown(open_app())
    monkeypatch.setenv("AGENT_RESEARCH_DEMO", "true")
    assert "Sample answers" in shown(open_app())


@pytest.mark.parametrize(("depth", "rounds"), [("quick", 1), ("standard", 2), ("deep", 3)])
def test_depth_sets_the_number_of_rounds(desk, depth, rounds):
    app = open_app()
    app.segmented_control(key="depth").set_value(depth)
    app = ask(app)
    with desk.store.sessions() as session_:
        from sqlalchemy import text

        saved = session_.scalar(text("SELECT request FROM research_jobs WHERE request->>'query' LIKE 'When did rail%'"))
    assert (saved["depth"], saved["max_iterations"]) == (depth, rounds)


def test_full_report_reads_as_a_document(owned_store, desk, monkeypatch):
    claim = {"confidence": 0.9, "limitations": [], "evidence_ids": ["e1"]}
    reply = {
        "report": {"data": {
            "title": "Is it worth it?", "executive_summary": "Yes.", "methodology": "Searched.", "conclusion": "Use it.",
            "key_findings": [{**claim, "statement": "Yes, it **saves** money.", "part": "answer"},
                             {**claim, "statement": "It costs $5.", "part": "detail", "subquestion_id": "q1"},
                             {**claim, "statement": "One more fact."},
                             {**claim, "statement": "Use it between tasks.", "part": "conclusion"}],
            "sections": [{"subquestion_id": "q1", "heading": "What does it *cost*?"}],
            "comparison_tables": [], "limitations": ["Few studies exist."], "sources": ["s1"], "disagreements": []}},
        "sources": [{"source_id": "s1", "title": "Price list", "canonical_url": "https://price.example/a"}],
        "citations": [{"evidence_id": "e1", "source_id": "s1"}],
        "execution_metadata": {"search_count": 8, "extraction_count": 20, "estimated_cost": None}}
    desk.submit()
    desk.work()
    monkeypatch.setattr("agent_research.frontend.client.Api.report", lambda self, job: reply)
    page = open_app("job", job=desk.job)
    headings = [item.value for item in page.subheader]
    order = ["Summary", "cost", "Other findings", "Conclusion", "Limits", "Sources"]
    places = [next(i for i, text in enumerate(headings) if word in text) for word in order]
    assert places == sorted(places)
    text = [item.value for item in page.text]
    assert "Yes, it **saves** money. [1]" in text and "Use it between tasks. [1]" in text
    assert "*cost*" not in "".join(headings)
    assert "8 searches" in shown(page) and "20 pages" in shown(page)


def test_reading_list_shows_a_summary_a_type_and_a_link(desk, monkeypatch):
    reply = {
        "report": {"data": {
            "title": "Is it worth it?", "executive_summary": "Yes.", "methodology": "Searched.", "conclusion": "Use it.",
            "key_findings": [], "comparison_tables": [], "limitations": [], "sources": [], "disagreements": [],
            "reading": [{"source_id": "s1", "summary": "It **measures** cost."}, {"source_id": "s2", "summary": None},
                        {"source_id": "gone", "summary": "No link."}]}},
        "sources": [], "citations": [],
        "reading_sources": [
            {"source_id": "s1", "title": "A cost study", "canonical_url": "https://arxiv.org/abs/1"},
            {"source_id": "s2", "title": "A tool", "canonical_url": "https://github.com/a/b"}]}
    desk.submit()
    desk.work()
    monkeypatch.setattr("agent_research.frontend.client.Api.report", lambda self, job: reply)
    page = open_app("job", job=desk.job)
    text = shown(page)
    assert "Further reading" in text and "It **measures** cost." in text and "No link." not in text
    assert "Research paper" in text and "arxiv.org" in text and "Code" in text
    from streamlit.testing.v1 import AppTest as _  # noqa: F401
    links = [item.proto.url for item in page.get("link_button")]
    assert links == ["https://arxiv.org/abs/1", "https://github.com/a/b"]


def test_every_research_shows_its_cost(owned_store, desk):
    from decimal import Decimal

    from sqlalchemy import text

    desk.submit()
    desk.work()
    with desk.store.sessions.begin() as session_:
        session_.execute(text("UPDATE research_run_attempts SET actual = :none"), {"none": Decimal(0)})
        session_.execute(text("UPDATE research_run_attempts SET actual = 0.081 WHERE operation_key = "
                              "(SELECT min(operation_key) FROM research_run_attempts)"))
    assert "Model cost: about $0.081" in shown(open_app("jobs")).replace("\\", "").replace("\u2060", "")
    assert "Model cost: about $0.081" in shown(open_app("job", job=desk.job)).replace("\\", "").replace("\u2060", "")
