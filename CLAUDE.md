# CLAUDE.md

@AGENTS.md

The rules above (phase order, plan first, test first, how to talk to the user) come from `AGENTS.md`. Change them there. This file adds how the code works and how to run it.

## What this is

An API that takes a research question and returns a job ID. A separate worker searches the web, reads pages, checks the evidence, and saves a cited report. Python 3.12+, uv, FastAPI, LangGraph, PostgreSQL, Redis. A separate Streamlit frontend calls the API.

## Current work

The nine blueprint phases and the nine **architecture update** phases are built and checked offline. The frontend is recorded in `implementations/frontend/`. Read these before planning or coding:

- `implementations/architecture-update/PLAN.md` for the phase order and open decisions
- `implementations/architecture-update/DESIGN.md` for the target workflow
- `implementations/architecture-update/STATUS.md` for what is done
- `implementations/architecture-update/NN-name/DESIGN.md` for the phase in hand

`implementations/01-foundation` to `09-deployment` record the original rollout. The architecture update has its own `01-foundation` to `09-release`, so give the full path when naming a phase. `implementations/` is ignored by Git, so searches that respect `.gitignore` skip it.

## Commands

Run from the project root in PowerShell. If `uv run` hits a cache permission error, use `.venv/Scripts/python.exe -m ...` instead.

```powershell
# Install (add --group worker --group evaluation for the page reader and the DeepEval checks,
# and --group frontend for the screens and their tests)
uv sync --locked

# Unit tests, one file, one test
uv run --offline --locked --no-sync pytest -q tests/unit
uv run --offline --locked --no-sync pytest -q tests/unit/test_pipeline_graph.py
uv run --offline --locked --no-sync pytest -q tests/unit/test_pipeline_graph.py -k name_of_test

# Types
uv run --offline --locked --no-sync pyrefly check src/agent_research scripts

# Report quality against saved scores (10 cases, then 50). No database or keys
uv run --offline --locked --no-sync python -m scripts.run_evaluation_offline --profile fast
uv run --offline --locked --no-sync python -m scripts.run_evaluation_offline --profile full

# Run ten fixed questions through both workflows and compare them (needs the test database)
uv run --offline --locked --no-sync python -m scripts.compare_workflows_offline --profile full

# Demos with fixed replies (need the test database). Also rail-follow-up and rail-conflict
uv run --offline --locked --no-sync python -m scripts.run_research_offline --case rail-notice
uv run --offline --locked --no-sync python -m scripts.run_recovery_offline --case restart-after-search
uv run --offline --locked --no-sync python -m scripts.run_actions_offline --case compare
uv run --offline --locked --no-sync python -m scripts.run_approval_offline

# The screens with a real Keycloak sign-in and one sample report (needs Docker, the test database, and Redis).
# --live makes paid calls, so ask first. Its reports are real user data in the Docker volume agent-research-frontend-data. Never delete it
uv run --offline --locked --no-sync python -m scripts.run_frontend_local

# Compare the workflow with its saved baseline (needs the test database)
uv run --offline --locked --no-sync python -m scripts.record_workflow_baseline

# All local release checks (need the test database). Add --strict to fail on skipped tests
uv run --offline --locked --no-sync python -m scripts.check_release --local --checks-only
```

`scripts.rehearse_upgrade` runs the last release and the new one against one Docker test database, and takes about 10 minutes. See `docs/operations.md` for the image tags it needs.

### Test database

Integration tests and demos need `AGENT_RESEARCH_TEST_DATABASE_URL`. It must point at a database named exactly `agent_research_test` on localhost. Without it, every integration test **skips**, and the run still looks green. Read the skip count.

Each database test creates its own schema and drops it afterwards, so separate pytest processes can share one test database. The Redis tests also need `AGENT_RESEARCH_TEST_REDIS_URL`.

`tests/integration/test_recovery_benchmark.py` is the slow one (several minutes). Its three cases are independent. Select one with `-k extract`, `-k synthesize`, or `-k verify`. Each worker in this test has a 90-second limit, and it fails on a busy machine. Run its cases one at a time, with nothing else running. Other test files can run about four at a time.

### `.env` affects tests

`Settings()` reads `.env` from the current folder, and empty environment variables do not override it. With a real Tavily key in `.env`, `test_production_worker_requires_tavily_credentials` fails. Pass `_env_file=None` when a test builds `Settings`. The API service factory (`deployment/api.py`) and the worker already ignore `.env`.

`scripts/run_benchmark_pilot.py` can make paid calls. Ask before any live run.

## How a job runs

0. `POST /api/v1/questions` (`research/services/question.py`) may answer a simple question with one model call and no job. Otherwise it queues a job like any other. It is off unless `AGENT_RESEARCH_DIRECT_ANSWERS_ENABLED` is set and the app starts through `deployment/api.py`.
1. `api/routes/research.py` checks the caller, the rate limit, and the `Idempotency-Key`, then `ExecutionJournal.submit` saves a queued job.
2. `workers/postgres.py` claims the job (`FOR UPDATE SKIP LOCKED`, with a lease that expires) and calls `run_research`.
3. `research/services/run.py` wires everything together: limits, budget, model router, replay wrappers, checkpoints, and the final status. Start here to understand a run.
4. `agent/graph.py` defines the one LangGraph workflow: `plan → search → extract → assess → (search again, or synthesize) → verify`. `assess` exists only when a quality reviewer is passed. With `AGENT_RESEARCH_RESEARCH_ACTIONS_ENABLED` on, new jobs use `act` in place of `search` and `extract`: the model proposes one action per turn and `agent/nodes/actions.py` checks it, then runs it. `agent/nodes/report_review.py` then decides after each check: revise the draft (at most twice), return to `act`, or finish with the best checked report. Off by default.
5. The report is `completed`, or `partial` if any issue remains. Other outcomes are `failed`, `timed_out`, and `canceled`.
6. New approval requests can be refused with `AGENT_RESEARCH_APPROVAL_REQUESTS_ENABLED=false`. With `require_approval` or `deliver_to`, the job stops at `awaiting_approval` instead. `ExecutionJournal.pause` saves a draft version and gives up the claim, so no worker is held. The owner reads `/draft` and answers through `/review`. An edit reopens the same graph thread at the draft step. Only approval saves a report. A wait ends as `expired` after 7 days.
7. `workers/delivery.py` sends an approved report at most once. Only `LocalOutbox` (a stand-in for tests and the demo) exists. The production API and worker set up no recipient rule and no sender.

| Folder in `src/agent_research/` | Job |
|---|---|
| `agent/nodes/` | Graph steps. `retrieve.py` searches and reads, `actions.py` runs one checked action per turn, `quality_steps.py` and `quality.py` judge evidence and claims, `reporting.py` checks the draft |
| `research/` | Pydantic contracts, provider interfaces, repositories, `ResearchStore` |
| `reliability/` | Job journal and claims, replay of saved calls, budget, retry, provider breaker |
| `llm/` | Model router. OpenAI first, xAI backup, both through Cloudflare AI Gateway |
| `tools/` | Tavily search, page reader, URL safety rules |
| `guardrails/` | Tool allowlist, untrusted page text, submission limits |
| `evaluation/` | Offline scoring, saved baselines, benchmark data |
| `deployment/` | Production API factory, Keycloak sign-in, Redis, health |
| `frontend/` | Streamlit screens. Calls the API over HTTP and imports nothing else from this package |
| `observability/` | OpenTelemetry and Langfuse with safe fields only |

## Rules that are easy to break

- **Replay order.** Saved search, page, and model calls are keyed by their position in a run. Adding, removing, or reordering calls inside a step can break jobs already in progress. `run.py` has a `format_version` branch for older runs. Follow that pattern. Versions: 1 is the oldest, 2 is the search workflow, 3 is the action loop. A resumed job follows its saved version, not the switch.
- **Runtime state.** `ModelCalls`, `Retrieval`, and `QualitySteps` each have `snapshot()` and `restore()`. New mutable fields must be in both, or they are lost when a worker restarts.
- **Outside calls go through the wrappers.** In a worker run, use the `Replay*` classes and the shared budget. Retries and fallbacks count against the same job budget.
- **Never resend blindly.** After an unclear send, look up the recorded result. Without one, the delivery is `held` for a person.
- **Waiting is not working.** `resume_seconds` holds the working time left during a pause. Decisions lock the run row, so the first one wins.
- **Report after saving.** Journal changes that people watch go through `_recorded` and `_notice`, which log and trace only after the commit. New trace names and values must be listed in `observability/runtime.py`.
- **Limits only go down.** The caps are 3 rounds, 15 searches, 30 pages, 180 seconds, and $0.50. Settings can lower them.
- **Save time for the report.** `Retrieval.has_time` stops page reading, new rounds, and new actions while there is still time to write. Check it before adding any slow step. It may only skip calls at the end of a step.
- **Spend before a job exists still counts.** A routing call is saved with the job as a `question:model:N` attempt, and the worker starts with that amount held.
- **Internal documents are test-only.** The production worker and API pass no document reader. A real source needs its own approval.
- **Check access again.** `guardrails/access.py` covers every document a job read, before each step, report, draft, approval, edit, and send. It refuses when no reader is set. Pass `documents` to `create_app` and `DeliveryWorker` too, not only to the research worker.
- **IDs must survive a retry.** A step can run again after its rows were saved. Build evidence IDs from the source and position, never at random.
- **Screens show untrusted text.** Reports hold model and web text. Use `st.text`, or `plain()` where Streamlit reads Markdown. Never turn on unsafe HTML.
- **Admin is a token role.** `deployment/oidc.py` reads it after the normal token checks. Hiding a page is not protection. Admin replies hold counts only.
- **Ownership.** Store and repository calls take `owner_id`. A job the caller does not own returns 404.
- **Page text is data.** Pass evidence to a model through `safe_evidence`. Keep prompts, replies, page text, and keys out of logs and traces.
- **Model replies are suggestions.** App code checks evidence IDs, quotes, and coverage before anything is published.
- **Going back is a marker change.** `docs/operations.md` describes it, and `deployment/rollback.py` says when it is safe. Never run `alembic downgrade` on real data. New run columns need server defaults, so older code can still insert rows.
- **Migrations add, never remove.** Add a new numbered file in `migrations/versions/`. `/health/ready` and the worker both wait for the latest revision.
- **Saved scores and datasets are versioned.** Add a new version instead of editing `evaluation/data/*-vN.json` to make a check pass. `compare_workflows_offline` fails on lower scores and only prints cost and call changes. The user chose to keep those report-only.
- **Calendar special case.** `agent/nodes/calendar.py` handles leap-year questions only. Run the mixed-topic tests before changing or removing it.
