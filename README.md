# agent-research

agent-research is a research agent for complex questions. It is designed to break a question into smaller parts, gather evidence, and return a cited report that shows disagreements and gaps.

## What runs today

The new `agent_research` package has a FastAPI foundation. It validates settings, records safe request logs, and checks whether PostgreSQL is ready. Health checks need no model keys.

Phase 2 adds validated research data and local storage. It saves plans, sources, evidence, and report versions under an owned job. Each report cites evidence from that job.

Phase 3 adds an offline research workflow. It runs one round of planning, search, page reading, and report writing. The sample uses fixed replies and needs no model keys.

Phase 4 adds evidence checks and follow-up searches. It can save both sides of a dispute and leave unsupported claims out of the report.

Phase 5 adds retries, backup routing, and worker recovery. PostgreSQL holds queued jobs and saved LangGraph progress. A new worker can resume the same job after the old worker stops.

Phase 6 adds request size limits, job ownership checks, and limits on which tools can run. A saved report can cite only evidence from its own run.

Phase 7 adds local traces (timed records) and metrics (counts and measurements). They can follow a job through a worker restart without collecting prompts, replies, or keys.

Phase 8 scores research reports for citation support, coverage, source quality, and completeness. PostgreSQL can save scores for an exact report version and its cost.

Phase 9 adds separate Docker targets for the API and worker. It includes local release checks and a test stack with fixed providers. See the [operations guide](docs/operations.md).

The frontend lets people sign in with Keycloak, ask questions, follow progress, approve drafts, and read cited reports. Admins also see queue health and cost. See [Run the frontend](docs/operations.md#run-the-frontend).

The [system design](docs/system-design.md) explains how all the parts fit together, with diagrams.

## Model gateway

Research runs send model requests through Cloudflare AI Gateway. OpenAI is the first choice and xAI is the backup. Both use the same job budget.

Name a gateway and store your OpenAI and xAI provider credentials in Cloudflare. Use the default provider key for each. Give the worker a Cloudflare API token scoped to running that gateway. Set the account ID, gateway ID, both model references, and a safe charge limit for each call. Use `openai/<model>` and `xai/<model>` from the model catalog. Copy the setting names from [.env.example](.env.example). Supply the settings through the worker's runtime environment. [Cloudflare REST API](https://developers.cloudflare.com/ai-gateway/usage/rest-api/) · [Stored provider keys](https://developers.cloudflare.com/secrets-store/integrations/ai-gateway/)

The app skips the gateway cache, requests one gateway attempt, and disables payload logging. It requires stored provider credentials to avoid automatic Unified Billing. Cloudflare's core gateway features are free. Your model providers can still charge for inference (generating a reply). [Cloudflare pricing](https://developers.cloudflare.com/ai-gateway/reference/pricing/)

The research service uses those settings when called without an explicit test model or router. The offline demos use fixed replies and need no keys.

```powershell
uv sync --locked
docker compose --env-file .env.example up -d --wait postgres
$env:AGENT_RESEARCH_DATABASE_URL = 'postgresql+psycopg://agent_research:local_dev_only@127.0.0.1:55432/agent_research'
uv run --locked alembic upgrade head
uv run --locked uvicorn agent_research.main:create_app --factory --no-access-log
```

On localhost port `8000`, `/health/live` checks whether the app can respond. `/health/ready` checks PostgreSQL and the migration version. It returns `503` when the database is unavailable or behind. The sample credentials above are for local development.

Research routes use `/api/v1/research`. They reject requests until the app gets a trusted caller check. Submissions also require a rate limiter and an `Idempotency-Key` header (a key reused when retrying the same submission). The app accepts a Redis client evaluator for shared limits. Live authentication is still a separate setup step.

`POST /api/v1/questions` takes the same request and can answer simple questions right away. It returns `200` with an answer, or `202` with a research job. Current, cited, internal, or unclear questions go to research. Send `"mode": "research"` to always get a job. Direct answers are off by default, so every question becomes a job until you turn them on. See the [operations guide](docs/operations.md).

Run the test suite with the installed packages.

```powershell
uv run --offline --locked pytest -q
```

The PostgreSQL tests run when `AGENT_RESEARCH_TEST_DATABASE_URL` points at a dedicated local database named `agent_research_test`. With that database ready, run this local example to save and read a rail research report without model keys.

```powershell
uv run --offline --locked pytest -q tests/integration/test_research_persistence.py -k repository_round_trips_owned_job
```

The app's storage service can use lower limits from settings. The defaults are 5,000 query characters, three rounds, and $0.50 per job. Use `AGENT_RESEARCH_MAX_QUERY_LENGTH`, `AGENT_RESEARCH_MAX_ITERATIONS`, and `AGENT_RESEARCH_MAX_BUDGET_USD`.

With the same local test database ready, run the Phase 3 rail demo.

```powershell
uv run --offline --locked python -m scripts.run_research_offline --case rail-notice
```

Use `--format json` for machine-readable output. The demo saves and reads back report version 1, then removes its temporary test tables. The real page parser (Trafilatura) needs a local install. The demo uses a fixed HTML fixture and a small test reader.

Try the Phase 4 examples with the same local database.

```powershell
uv run --offline --locked python -m scripts.run_research_offline --case rail-follow-up
uv run --offline --locked python -m scripts.run_research_offline --case rail-conflict --format json
```

The first finds a separate notice about the cause. The second keeps both dates and cites both notices.

New jobs can also let the model choose one checked action at a time: search, read a page, read an allowed document, or calculate. This is off by default. The example uses made-up documents and fixed replies. `--case blocked` shows a private document and an unknown tool being refused. `--case revise` shows a wrong claim being rejected and corrected.

A job can also wait for its owner before the report is published. Send `"require_approval": true` when you submit it. Read the draft at `/api/v1/research/{job_id}/draft`, then post `approve`, `request_edits` (with `notes`), or `reject` and the `draft_version` to `/api/v1/research/{job_id}/review`. A draft expires after 7 days. The service cannot send email yet. `python -m scripts.run_approval_offline` shows an edit, an approval, and one message to a local stand-in. Add `--case revoked` to see a send stop because the owner lost access to a source.

```powershell
uv run --offline --locked python -m scripts.run_actions_offline --case compare
```

With the same local test database ready, run the two-process worker restart example.

```powershell
uv run --offline --locked python -m scripts.run_recovery_offline --case restart-after-search
```

The first worker stops after saving a search. A second process reads the saved progress and writes one cited report. The example uses fixed replies and clears its temporary tables.

Run the offline trace demo with the same database.

```powershell
uv run --offline --locked python -m scripts.run_observability_offline --case rail-restart
```

Use `--case approval-restart` to follow one approval and one local send in the same trace.

The `rail-restart` case prints one trace ID, two worker claims, one search, and the known cost. OpenTelemetry keeps the demo records in memory. The demo uses a fake Langfuse receiver. App tracing is off by default. Set `AGENT_RESEARCH_OBSERVABILITY_MODE=offline` to enable local collection.

## Check research quality offline

The fast check uses 10 saved examples. The full check uses 50. Both need only the installed packages.

```powershell
uv run --offline --locked --no-sync python -m scripts.run_evaluation_offline --profile fast
uv run --offline --locked --no-sync python -m scripts.run_evaluation_offline --profile full
```

Add `--regression-case rail-gap` to the fast command to remove a required citation in memory. The check reports the broken case and exits with code 1.

Use `--candidates PATH` to score your own local report snapshots. The JSON file maps case IDs to entries with `report`, `evidence`, and `sources`. The check flags missing cases. The bundled examples exercise the scoring rules with fixed data.

DeepEval (a tool for judging report quality) is optional. Local tests use fixed scores to check how the app handles its results. The real package still needs a local install and check.

Compare the search workflow with the updated one on ten fixed questions. This needs the test database.

```powershell
uv run --offline --locked --no-sync python -m scripts.compare_workflows_offline --profile full
```

It shows route, status, coverage, cost, and time for both. It fails on an unsupported claim, private text, overspending, an early release, or a lower score. Replies are fixed, so it does not measure a live model.

## Target architecture

agent-research is a modular monolith (one codebase with clear parts). FastAPI accepts a question and returns a job ID. A separate worker process runs one LangGraph workflow. PostgreSQL stores jobs, evidence, reports, and separate graph checkpoints (saved copies of progress).

| Area | Blueprint choice |
|---|---|
| Language and setup | Python 3.12+, uv, Pydantic v2, and Pydantic Settings |
| Research | LangGraph and LangChain. Cloudflare AI Gateway sends requests to OpenAI first, with xAI as backup |
| Retrieval | Tavily search, HTTPX for fetching, and Trafilatura for extracting page text |
| Storage | PostgreSQL, SQLAlchemy 2.x, Alembic, and the LangGraph PostgreSQL checkpointer |
| Job handling | Separate API and worker processes, a durable queue, and Redis for rate limits |
| Safety and evaluation | Pydantic, Python rules, DeepEval, DeepTeam, and pytest |
| Logs and deployment | Langfuse, OpenTelemetry, Docker, and GitHub Actions |

The first release exposes an API for research jobs and reports. Streaming progress comes later. A separate Streamlit frontend uses that API.

## Phase order

1. Project foundation with settings, FastAPI, and local PostgreSQL.
2. Research contracts, stored records, and provider interfaces.
3. One working research pipeline with OpenAI and source extraction.
4. Evidence scoring, follow-up search, and citation checks.
5. Retries, fallback, queued jobs, checkpoints, and recovery.
6. Guardrails and defensive security checks.
7. Langfuse, OpenTelemetry, and cost records.
8. DeepEval cases, scoring, and regression checks.
9. Docker deployment and release checks.

The local engineering blueprint, plan, phase designs, and progress live under `implementations/`. Git ignores that folder. Earlier prototype plans are saved in `implementations/archive/prototype/`. See [AGENTS.md](AGENTS.md) for the workflow.

## Working on the next phase

See `implementations/09-deployment/` for local release results. DeepEval, Langfuse, and DeepTeam still need local packages for their library checks.
