# agent-research

agent-research is a research agent for complex questions. It is designed to break a question into smaller parts, gather evidence, and return a cited report that shows disagreements and gaps.

## What runs today

The new `agent_research` package has a FastAPI foundation. It validates settings, records safe request logs, and checks whether PostgreSQL is ready. Health checks need no model keys.

```powershell
uv sync --locked
docker compose --env-file .env.example up -d --wait postgres
$env:AGENT_RESEARCH_DATABASE_URL = 'postgresql+psycopg://agent_research:local_dev_only@127.0.0.1:55432/agent_research'
uv run --locked alembic upgrade head
uv run --locked uvicorn agent_research.main:create_app --factory --no-access-log
```

On localhost port `8000`, `/health/live` checks whether the app can respond. `/health/ready` checks PostgreSQL and the migration version. It returns `503` when the database is unavailable or behind. The sample credentials above are for local development.

Run the unit tests and the earlier offline prototype like this.

```powershell
uv run --locked pytest -q
uv run --locked python main.py --offline --case evidence-checks
```

The PostgreSQL test runs when `AGENT_RESEARCH_TEST_DATABASE_URL` points at a dedicated local database named `agent_research_test`. See `implementations/01-foundation/DESIGN.md` for the setup and test commands.

## Target architecture

agent-research is a modular monolith (one codebase with clear parts). FastAPI accepts a question and returns a job ID. A separate worker process runs one LangGraph workflow. PostgreSQL stores jobs, evidence, reports, and separate graph checkpoints (saved copies of progress).

| Area | Blueprint choice |
|---|---|
| Language and setup | Python 3.12+, uv, Pydantic v2, and Pydantic Settings |
| Research | LangGraph and LangChain. OpenAI first, with a secondary provider behind an app interface |
| Retrieval | Tavily search, HTTPX for fetching, and Trafilatura for extracting page text |
| Storage | PostgreSQL, SQLAlchemy 2.x, Alembic, and the LangGraph PostgreSQL checkpointer |
| Job handling | Separate API and worker processes, a durable queue, and Redis for rate limits |
| Safety and evaluation | Pydantic, Python rules, DeepEval, DeepTeam, and pytest |
| Logs and deployment | Langfuse, OpenTelemetry, Docker, and GitHub Actions |

The first release exposes an API for research jobs and reports. Streaming progress comes later. The first release has no dashboard.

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

Phase 2 adds the request, plan, source, and report formats and the code that saves and reads them. Write its detailed design and run the first failing test before changing application code. Record the work in `implementations/02-domain/`.
