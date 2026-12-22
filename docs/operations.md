# Release and recovery

## Run the local checks

Use installed packages and a dedicated local database named `agent_research_test`. Start it with the existing Compose file and point `AGENT_RESEARCH_TEST_DATABASE_URL` at it. See the [README](../README.md) for PostgreSQL setup.

```powershell
uv run --offline --locked --no-sync python -m scripts.check_release --local --checks-only
```

This runs the code and database tests, the safety checks, and both research score sets. There are no model calls.

To include the shared request-limit test, set `AGENT_RESEARCH_TEST_REDIS_URL` to a dedicated Redis server on localhost. The test uses the same local PostgreSQL database setting and starts two API instances with a fixed caller check.

To include Docker, set `AGENT_RESEARCH_PYTHON_IMAGE` and `AGENT_RESEARCH_UV_IMAGE` to cached image references ending in their exact `@sha256:…` IDs. The Docker build also needs the locked Linux packages in the local BuildKit uv cache. The test stack needs cached `postgres:17-alpine` and `redis:7.4-alpine` images.

```powershell
uv run --offline --locked --no-sync python -m scripts.check_release --local
```

The local command builds with network access disabled. It starts a fresh test stack, applies migrations, and queues a rail research job. Two worker containers complete the job in turn. The check restarts the API, reads the report, and restores a backup into a separate test database. Successful rehearsals record both image IDs under `implementations/09-deployment/`.

After building the worker, check its page reader with the saved HTML notice.

```powershell
$env:AGENT_RESEARCH_TEST_WORKER_IMAGE = 'agent-research-worker:local'
uv run --offline --locked --no-sync pytest -q tests/release/test_worker_image.py
```

## Run the service images

- Apply `python -m alembic upgrade head` once using the API image and a migration account. The API and worker use runtime database accounts. Both wait for the expected schema (database table layout).
- Set `AGENT_RESEARCH_ENVIRONMENT=production` and supply credentials at runtime. Set the worker's Tavily and Portkey settings. The worker image includes Trafilatura (the page reader).
- The API expects `AGENT_RESEARCH_AUTH_FACTORY=module:factory` to provide a trusted check from bearer token to owner ID. Set `AGENT_RESEARCH_REDIS_URL` for the built-in redis-py client. Set `AGENT_RESEARCH_REDIS_FACTORY=module:factory` if you need to supply your own Redis connection. The factory receives the secret Redis URL and a timeout. The sample test stack uses fixed adapters.
- Use `/health/live` and `/health/ready` to tell apart a running API and a ready database. Run `python -m agent_research.workers --healthcheck` in a worker container to check its last heartbeat. Use `scripts.check_release_health` for queue counts and provider state observed from recent work.
- Keep PostgreSQL and Redis private. Measure connections, memory use, and job wait times before setting production limits.

## Recover a release

1. Pause new job claims. Keep the last working image IDs and take a database backup before changing its schema.
2. If the candidate fails, check which revision the earlier images expect. Start them against the current database only if the revisions match.
3. For a revision mismatch, restore the backup to a fresh database first. Check job and report counts. Account for writes made after the backup before switching traffic.
4. Start a worker and confirm a queued job can finish before opening traffic.

Production hosting, the registry, caller checks, secret storage, and live service access need approval before promotion. GitHub Actions runs the same local checks. Its manual rehearsal can build images when pinned build inputs have been set.
