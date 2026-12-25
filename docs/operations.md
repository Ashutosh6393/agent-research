# Release and recovery

## Run the local checks

Use installed packages and a dedicated local database named `agent_research_test`. Start it with the existing Compose file and point `AGENT_RESEARCH_TEST_DATABASE_URL` at it. See the [README](../README.md) for PostgreSQL setup.

```powershell
uv run --offline --locked --no-sync python -m scripts.check_release --local --checks-only
```

This runs the code and database tests, the safety checks, and both research score sets. There are no model calls.

To include the shared request-limit test, set `AGENT_RESEARCH_TEST_REDIS_URL` to a dedicated Redis server on localhost. The test uses the same local PostgreSQL database setting and starts two API instances with a fixed caller check. Add `--strict` to reject skipped tests. The full release check always rejects them. Install the worker and evaluation package groups before running the strict checks. The DeepEval and DeepTeam checks use fixed judge replies.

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
- Set `AGENT_RESEARCH_ENVIRONMENT=production` and supply credentials at runtime. Set the worker's Tavily and Cloudflare AI Gateway settings. The worker image includes Trafilatura (the page reader).
- Set `AGENT_RESEARCH_OIDC_ISSUER` and `AGENT_RESEARCH_OIDC_AUDIENCE` for Keycloak sign-in. Use `AGENT_RESEARCH_AUTH_FACTORY=module:factory` to supply a different caller check. Set `AGENT_RESEARCH_REDIS_URL` for the built-in redis-py client. Use `AGENT_RESEARCH_REDIS_FACTORY=module:factory` to supply your own Redis connection. The sample test stack uses fixed adapters.
- Set `AGENT_RESEARCH_DIRECT_ANSWERS_ENABLED=true` on the API to let it answer simple questions with a model call. The API then needs the same Cloudflare settings as the worker, and stops at startup if they are missing. Set it to `false` and restart the API to send every question to research. This setting applies to the service entry point (`agent_research.deployment.api:create_service`).
- Set `AGENT_RESEARCH_RESEARCH_ACTIONS_ENABLED=true` on the worker to let new jobs choose one action at a time: search, read a page, or calculate. A job allows at most 8 choices, and each one is a model call within the job budget. A report with rejected claims can be revised twice, or sent back for more research, within the same budget. Set it to `false` and restart the worker to return new jobs to the fixed search steps. Running jobs finish on the workflow they started with. The production worker has no internal documents to read.
- A job submitted with `require_approval` stops at `awaiting_approval` and holds no worker. Waiting does not use its 180 seconds. A worker marks the job `expired` after 7 days without a decision. An owner can ask for 3 edits within the same job budget and time. If an edit fails, the earlier draft comes back as a new version with `edits_applied: false`.
- Requests with `deliver_to` are refused with `delivery_unavailable`, because no email sender is set up. A delivery marked `held` had an unclear result. Check with the email provider before doing anything else, because the app never sends it again.
- A report that used an internal document returns `source_access_denied` if its owner loses access, or if access cannot be checked. A send stops for the same reason and is marked `held`. The report returns when access does.
- Set `AGENT_RESEARCH_APPROVAL_REQUESTS_ENABLED=false` on the API to refuse new approval and delivery requests with `approval_unavailable`. Waiting drafts can still be read and decided.
- Use `/health/live` and `/health/ready` to tell apart a running API and a ready database. Run `python -m agent_research.workers --healthcheck` in a worker container to check its last heartbeat. Use `scripts.check_release_health` for queue counts and provider state observed from recent work.
- Keep PostgreSQL and Redis private. Measure connections, memory use, and job wait times before setting production limits.

The operator health command reports PostgreSQL, Redis, worker freshness, queue wait, provider state, and aggregate model spend. Set `--max-queue-wait-seconds` on `python -m scripts.check_release_health` to flag a queue that exceeds your limit.

For OpenTelemetry export, set `AGENT_RESEARCH_OBSERVABILITY_MODE=otlp` and `AGENT_RESEARCH_OTLP_ENDPOINT` to the collector base URL. The API and worker send safe trace fields and aggregate measurements. The app accepts HTTP for loopback tests and HTTPS for remote collectors.

To export model metadata to an approved Langfuse server, also set its base URL and both Langfuse keys. The SDK gets checked fields such as model name and token counts. Prompts and replies stay out of the export.

A job's trace also shows each pause, decision, and send, with the seconds waited. It never holds edit notes, recipients, or report text. The measurements count open waits, decisions, deliveries by status, research actions, and revisions from saved rows, so a restart does not count them twice. Watch `deliveries_held`, because a person must settle each one. Counts of direct answers and their cost (`agent_research.questions`, `agent_research.question_cost_usd`) live in the API process and restart from zero with it. A tracing problem writes `trace_record_failed` to the log and leaves jobs alone.

## Check Keycloak sign-in locally

Start a local Keycloak dev instance on loopback and create a test realm and user. Add `agent-research-api` to the access token's audience (the API it can call). Configure the login client so it adds that audience only to access tokens. See the [Keycloak Docker guide](https://www.keycloak.org/getting-started/getting-started-docker) and [audience settings](https://www.keycloak.org/docs/latest/server_admin/index.html#_audience).

- Set `AGENT_RESEARCH_OIDC_ISSUER` to the exact realm URL, for example `http://127.0.0.1:58080/realms/agent-research-local`. Set `AGENT_RESEARCH_OIDC_AUDIENCE=agent-research-api`.
- Apply migrations. Add a row to `oidc_identities` with the exact issuer, Keycloak user ID as `subject`, and an existing `users.id` as `user_id`. Only linked users can call the API. To remove app access, remove the link. This leaves the user's research records in place.
- Send the signed access token in the `Authorization: Bearer` header. A token for a different API gets `401`. FastAPI fetches public keys from the configured realm. It uses no Keycloak admin credentials.

## Run the frontend

**Try it locally.** Set `AGENT_RESEARCH_TEST_REDIS_URL`, and `AGENT_RESEARCH_TEST_DATABASE_URL` for the sample mode, then run:

```powershell
uv sync --locked --group frontend
uv run --offline --locked --no-sync python -m scripts.run_frontend_local
```

**This is a demo.** Every question gets the same sample report. For real answers, install the page reader too with `uv sync --locked --group frontend --group worker`, then add `--live`. That uses the Tavily and Cloudflare keys in `.env`, so each question costs money (up to $0.50 for models, plus Tavily searches).

**What is kept.** Live reports stay in the Docker volume `agent-research-frontend-data` when the app or the computer stops. Sample reports are deleted. There is no backup. `docker volume rm agent-research-frontend-data` deletes every live report for good.

**Cost.** Each research shows its model cost, worked out from token counts and the list prices in `src/agent_research/llm/prices.py`. Update that file when a price or model changes. A model that is not listed shows "unknown". Tavily searches are not included.

It starts Keycloak, the API, a worker, and the screens at `http://localhost:8501`. The first start can take a few minutes. The two test people are in `scripts/fixtures/frontend-realm.json`. `admin` has the admin role and `researcher` does not. It needs the image `quay.io/keycloak/keycloak:26.8.4`.

**Set it up for real use:**

1. In Keycloak, create a confidential client for the frontend. Allow only the authorization code flow, require PKCE with `S256`, and set the exact redirect address `https://<frontend>/oauth2callback`.
2. Add the API audience to its access tokens, as described above.
3. Choose how long the access token lasts for this client. The frontend cannot renew it, and Keycloak's default is 5 minutes. A longer time means fewer sign-ins, but a removed admin role also lasts longer. Removing the `oidc_identities` link always works at once.
4. For admins, create a client named after `AGENT_RESEARCH_OIDC_AUDIENCE`, add the client role `admin` to it, and give people that role.
5. Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and fill it in. Git ignores that file. In Docker, mount it at `/app/.streamlit/secrets.toml`.
6. Build the image with `docker build --target frontend .`, and set `AGENT_RESEARCH_API_URL` to the API address. Serve it over HTTPS.

People still need a row in `oidc_identities`. Without one, the frontend asks them to sign in again and mentions missing access.

## Turn on the new features

1. Apply the migration, then start the new API and worker images. The older images stop working once the schema changes, so expect a short gap.
2. Keep direct answers and research actions off, and set `AGENT_RESEARCH_APPROVAL_REQUESTS_ENABLED=false`. Confirm that old jobs finish and old reports open.
3. Turn on one feature at a time and watch the health report before the next. Start with approval, then direct answers, then research actions.
4. Leave sending off. It needs an approved email provider and recipient rules first.

## Return to the older release

Turning the switches off is enough for most problems. Started jobs finish on their own workflow.

To return to images that expect `0009_research_run_stage`:

1. Turn the three switches off and stop new submissions. Keep the new worker running until started jobs finish. Owners must decide or cancel waiting drafts, or the drafts expire after 7 days.
2. Run `python -m agent_research.deployment.rollback` in the new API image. It prints counts and changes nothing. Go on only when it reports `"ready": true`.
3. Stop the API, the worker, and any delivery worker. Take a backup. Run the check again.
4. Run `python -m alembic stamp 0009_research_run_stage` in the new API image. This changes only the version marker. Do not run `alembic downgrade`, because it deletes decisions and delivery records.
5. Start the older images. Decisions and deliveries stay in the database. The older release cannot show or send them. It also cannot open a full report with sections (saved as format 3). Those open again after you return to the new release.

To come back, stop the older images, run `python -m alembic stamp 0010_report_approval`, and start the new ones. Deliveries listed as `pending` can then be sent, so review them before starting a delivery worker.

If you cannot wait for the check to pass, restore the backup instead. Follow the steps below.

Rehearse this path with the last release tagged `previous` and the new images tagged `local`. It uses a fresh local stack and takes about 10 minutes.

```powershell
docker tag agent-research-api:local agent-research-api:previous
docker tag agent-research-worker:local agent-research-worker:previous
# Build the new images, then:
uv run --offline --locked --no-sync python -m scripts.rehearse_upgrade
```

Tag the old images before building, because a build replaces `local`.

## Recover a release

1. Pause new job claims. Keep the last working image IDs and take a database backup before changing its schema.
2. If the candidate fails, check which revision the earlier images expect. Start them against the current database only if the revisions match, or after the steps above.
3. For a revision mismatch, restore the backup to a fresh database first. Check job and report counts. Account for writes made after the backup before switching traffic.
4. Start a worker and confirm a queued job can finish before opening traffic.

Production hosting, the registry, caller checks, secret storage, and live service access need approval before promotion. GitHub Actions runs the same local checks. Its manual rehearsal can build images when pinned build inputs have been set.
