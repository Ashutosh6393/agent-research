# DeepResearch AI

DeepResearch AI is a research agent for complex questions. It is designed to break a question into smaller parts, gather evidence, and return a cited report that shows disagreements and gaps.

## What runs today

The repo contains an earlier LangGraph prototype. It can run a fictional research case offline with fixed model and search replies. Use it to check behavior while the replacement is built.

```powershell
uv sync --locked
uv run --locked python main.py --offline --case evidence-checks
uv run --locked python -m unittest discover -s tests
```

The offline case needs no provider key. The current lock uses Python 3.13. The new package will verify the blueprint's Python 3.12+ target in Phase 1.

## Target architecture

DeepResearch is a modular monolith (one codebase with clear parts). FastAPI accepts a question and returns a job ID. A separate worker process runs one LangGraph workflow. PostgreSQL stores jobs, evidence, reports, and separate graph checkpoints (saved copies of progress).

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

Start with Phase 1. Add the `src/deepresearch/` package, settings, logs, API health endpoints, and local database setup. Write and run the first failing test before changing application code. Put the phase design and test results in `implementations/01-foundation/`.
