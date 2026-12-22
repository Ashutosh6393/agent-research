from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import text

from test_pipeline_run import owned_store as owned_store  # type: ignore[missing-import]


def test_api_and_worker_run_independently(owned_store):
    from scripts.release_fixture import fixture_api, fixture_worker

    engine, store, owner, _ = owned_store
    token = uuid4().hex
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": "release-smoke"}
    with TestClient(fixture_api(store.sessions, owner, token)) as api:
        accepted = api.post("/api/v1/research", headers=headers, json={"query": "When did rail service stop?"})
        assert accepted.status_code == 202
        job = accepted.json()["job_id"]
        assert fixture_worker(store, pause=True).run_once()
        assert api.get("/health/live").status_code == 200
        with engine.begin() as connection:
            execution = connection.scalar(text("SELECT id FROM research_runs WHERE job_id = :job"), {"job": job})
            connection.execute(text("UPDATE research_runs SET lease_until = now() WHERE id = :run"), {"run": execution})
        assert fixture_worker(store, pause=False).run_once()
        report = api.get(f"/api/v1/research/{job}/report", headers=headers)
        assert report.status_code == 200
        assert report.json()["execution_metadata"]["execution_id"] == str(execution)
        assert report.json()["report"]["version"] == 1
        assert len(report.json()["citations"]) == 1


def test_migration_mismatch_blocks_promotion(owned_store, tmp_path):
    from scripts.release_fixture import fixture_api
    from scripts.rehearse_release import record_candidate

    engine, store, owner, _ = owned_store
    manifest = tmp_path / "release.json"
    manifest.write_text("previous")
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = '0006_job_observability'"))
    with TestClient(fixture_api(store.sessions, owner, "fixed")) as api:
        assert api.get("/health/live").status_code == 200
        status = api.get("/health/ready").status_code
        assert status == 503
        assert not record_candidate(manifest, {"api": "candidate"}, ready=status == 200)
    assert manifest.read_text() == "previous"
