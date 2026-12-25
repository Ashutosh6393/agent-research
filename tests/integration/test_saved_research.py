"""Reports must outlive a restart of the local app, and each job must show its own cost."""

import json
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from scripts.run_frontend_local import ISSUER, REALM, add_people, saved_store
from scripts.run_recovery_offline import local_url


@pytest.fixture
def address():
    schema = f"saved_{uuid4().hex}"
    admin = create_engine(local_url())
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    try:
        yield local_url().update_query_dict({"options": f"-csearch_path={schema}"})
    finally:
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()


def owners(store):
    with store.sessions() as session:
        return dict(session.execute(text("SELECT subject, user_id FROM oidc_identities WHERE issuer = :i"),
                                    {"i": ISSUER}).tuples().all())


def test_a_restart_keeps_people_and_their_research(address):
    with saved_store(address) as store:
        add_people(store)
        first = owners(store)
        owner = next(iter(first.values()))
        job = ExecutionJournal(store).submit(owner, "keep-me", ResearchRequest(query="Is it still here?"))
    with saved_store(address) as store:
        add_people(store)
        assert owners(store) == first and len(first) == len(json.loads(REALM.read_text(encoding="utf-8"))["users"])
        assert store.get_job(owner, job).request.query == "Is it still here?"


def test_each_job_has_its_own_cost(address):
    with saved_store(address) as store:
        add_people(store)
        mine, other = list(owners(store).values())[:2]
        journal = ExecutionJournal(store)
        jobs = [journal.submit(mine, f"job-{number}", ResearchRequest(query="What does it cost?")) for number in range(3)]
        with store.sessions.begin() as session:
            for job, key, actual in [(jobs[0], "a", Decimal("0.02")), (jobs[0], "b", Decimal("0.03")),
                                     (jobs[1], "a", Decimal("0.01")), (jobs[1], "b", None)]:
                session.execute(text("INSERT INTO research_run_attempts (run_id, operation_key, provider, reserved, actual) "
                                     "SELECT id, :k, 'openai', 0.05, :a FROM research_runs WHERE job_id = :j"),
                                {"k": key, "a": actual, "j": job})
        assert store.model_costs(mine, jobs) == {
            jobs[0]: {"usd": "0.05", "calls": 2, "unpriced_calls": 0},
            jobs[1]: {"usd": "0.01", "calls": 2, "unpriced_calls": 1}}
        assert store.model_costs(other, jobs) == {}
