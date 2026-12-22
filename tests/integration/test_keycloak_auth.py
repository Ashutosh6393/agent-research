import json
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text

from agent_research.config import Settings
from agent_research.deployment.api import create_service
from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


@contextmanager
def serve_public_key(public_key):
    payload = json.dumps({"keys": [public_key]}).encode()

    class PublicKeys(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/realms/local/protocol/openid-connect/certs":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), PublicKeys) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/realms/local"
        finally:
            server.shutdown()
            thread.join()


def test_token_for_another_api_is_rejected(owned_store, monkeypatch):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    engine, _, owner, _ = owned_store
    signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key(), as_dict=True)
    public_key.update(kid="local-test", use="sig", alg="RS256")

    @contextmanager
    def allow_submissions(_url, _timeout):
        yield lambda *_args: 0

    monkeypatch.setattr(sys.modules[__name__], "allow_submissions", allow_submissions, raising=False)
    with serve_public_key(public_key) as issuer:
        settings = Settings.model_validate({
            "environment": "production",
            "database_url": engine.url.render_as_string(hide_password=False),
            "redis_url": "redis://127.0.0.1:6379/0",
            "redis_factory": f"{__name__}:allow_submissions",
            "auth_factory": None,
            "oidc_issuer": issuer,
            "oidc_audience": "agent-research-api",
        })
        app = create_service(settings=settings)
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO oidc_identities (issuer, subject, user_id) VALUES (:iss, :sub, :uid)"),
                               {"iss": issuer, "sub": "local-user", "uid": owner})
        now = datetime.now(timezone.utc)

        def submit(client, audience):
            token = jwt.encode(
                {"iss": issuer, "sub": "local-user", "aud": audience, "typ": "Bearer",
                 "iat": now, "exp": now + timedelta(minutes=5)},
                signing_key, algorithm="RS256", headers={"kid": "local-test"},
            )
            return client.post("/api/v1/research", headers={
                "Authorization": f"Bearer {token}", "Idempotency-Key": "oidc-test",
            }, json={"query": "When did rail service stop?"})

        with TestClient(app) as api:
            denied = submit(api, "other-api")
            assert denied.status_code == 401
            assert denied.headers["WWW-Authenticate"] == "Bearer"
            accepted = submit(api, "agent-research-api")
            assert accepted.status_code == 202
            with engine.connect() as connection:
                assert connection.scalar(text("SELECT user_id FROM research_jobs WHERE id = :id"),
                                         {"id": accepted.json()["job_id"]}) == owner
