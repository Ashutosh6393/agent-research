"""Who is signed in, and what an admin may see."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.deployment.api import create_service
from agent_research.guardrails.rate_limit import LocalSubmissionLimit
from agent_research.main import create_app
from agent_research.reliability.journal import ExecutionJournal
from agent_research.research.schemas import ResearchRequest
from test_keycloak_auth import serve_public_key  # type: ignore[missing-import]
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def signed_api(owned_store):
    """The production API with real signed tokens and a local public key."""
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    engine, _, owner, _ = owned_store
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    public.update(kid="local-test", use="sig", alg="RS256")
    with serve_public_key(public) as issuer:
        settings = Settings(_env_file=None, environment="production",
                            database_url=engine.url.render_as_string(hide_password=False),
                            redis_url="redis://127.0.0.1:6379/0", oidc_issuer=issuer, oidc_audience="agent-research-api")
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO oidc_identities (issuer, subject, user_id) VALUES (:i, 'local', :u)"),
                               {"i": issuer, "u": owner})

        def token(access=None, *, subject="local", audience="agent-research-api"):
            now = datetime.now(timezone.utc)
            return jwt.encode({"iss": issuer, "sub": subject, "aud": audience, "typ": "Bearer", "iat": now,
                               "exp": now + timedelta(minutes=5), "resource_access": access or {}},
                              key, algorithm="RS256", headers={"kid": "local-test"})

        # The lifespan connects to Redis, which these reads do not need.
        yield TestClient(create_service(settings=settings)), token


ADMIN = {"agent-research-api": {"roles": ["admin"]}}


def test_only_the_admin_role_for_this_api_opens_the_overview(signed_api):
    api, token = signed_api
    assert api.get("/api/v1/me", headers=bearer(token(ADMIN))).json()["admin"] is True
    assert api.get("/api/v1/admin/overview", headers=bearer(token(ADMIN))).status_code == 200
    for access in (None, {"other-api": {"roles": ["admin"]}}, {"agent-research-api": {"roles": ["viewer"]}},
                   {"agent-research-api": {"roles": "admin"}}, {"agent-research-api": None}, ["admin"]):
        headers = bearer(token(access))
        assert api.get("/api/v1/me", headers=headers).json()["admin"] is False
        denied = api.get("/api/v1/admin/overview", headers=headers)
        assert denied.status_code == 403 and denied.json()["error"]["code"] == "admin_required"


def test_an_admin_token_must_still_pass_every_sign_in_check(signed_api):
    api, token = signed_api
    for headers in ({}, bearer("nonsense"), bearer(token(ADMIN, audience="other-api")),
                    bearer(token(ADMIN, subject="not-linked"))):
        assert api.get("/api/v1/me", headers=headers).status_code == 401
        assert api.get("/api/v1/admin/overview", headers=headers).status_code == 401


def test_overview_has_counts_and_no_private_details(owned_store):
    _, store, owner, _ = owned_store
    app = create_app(settings=Settings(_env_file=None), readiness_probe=lambda: True, research_store=store,
                     authenticate=lambda _token: owner, submission_limit=LocalSubmissionLimit())
    app.state.is_admin = lambda supplied: supplied == "boss"
    job = ExecutionJournal(store).submit(owner, "one", ResearchRequest(query="Private rail question"))
    with TestClient(app) as api:
        reply = api.get("/api/v1/admin/overview", headers=bearer("boss"))
        assert api.get("/api/v1/admin/overview", headers=bearer("someone")).status_code == 403
    body = reply.json()
    # The shared setup already holds one queued job without a run.
    assert body["jobs"] == {"queued": 2} and body["queue"]["queued"] == 1
    assert body["queue"]["providers"]["openai"] == "unknown" and body["spend"]["known_cost_usd"] == "0"
    assert not any(secret in json.dumps(body) for secret in (str(job), str(owner), "Private rail"))


def test_without_a_role_check_nobody_is_an_admin_and_features_are_shown(owned_store):
    _, store, owner, _ = owned_store
    app = create_app(settings=Settings(_env_file=None, approval_requests_enabled=False), readiness_probe=lambda: True,
                     research_store=store, authenticate=lambda _token: owner, submission_limit=LocalSubmissionLimit())
    with TestClient(app) as api:
        assert api.get("/api/v1/me", headers=bearer("any")).json() == {
            "admin": False, "features": {"direct_answers": False, "approval_requests": False}}
        assert api.get("/api/v1/admin/overview", headers=bearer("any")).status_code == 403


def test_list_and_status_include_the_question(owned_store):
    _, store, owner, _ = owned_store
    app = create_app(settings=Settings(_env_file=None), readiness_probe=lambda: True, research_store=store,
                     authenticate=lambda _token: owner, submission_limit=LocalSubmissionLimit())
    job = ExecutionJournal(store).submit(owner, "one", ResearchRequest(query="When did rail service stop?"))
    with TestClient(app) as api:
        listed = {row["job_id"]: row["query"] for row in api.get("/api/v1/research", headers=bearer("t")).json()["items"]}
        assert listed[str(job)] == "When did rail service stop?"
        assert api.get(f"/api/v1/research/{job}", headers=bearer("t")).json()["query"] == "When did rail service stop?"
