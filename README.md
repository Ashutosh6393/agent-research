# agent-research

**Ask a hard question. Get a report where every finding links to its source.**

agent-research is a research assistant that runs on a server. You give it a question. It searches the web, reads the pages, compares what they say, and writes a report with citations. It also says what it could not find and where sources disagree.

**Contents:** [Why it exists](#why-it-exists) · [What you get](#what-you-get) · [Architecture](#architecture) · [How a question becomes a report](#how-a-question-becomes-a-report) · [Components](#components) · [Reliability](#what-happens-when-something-fails) · [Safety and limits](#safety-and-limits) · [Try it](#try-it) · [API](#use-the-api) · [Settings](#settings) · [Tests](#tests-and-quality-checks) · [Known limits](#known-limits)

## Why it exists

A chatbot can give a confident answer with invented facts or links. A search engine gives you links and leaves the reading to you.

This project sits between the two. It follows one main rule: **the AI model suggests, and ordinary code decides.** The model can propose a search or write a sentence. Code then checks that the source is real, the quote matches the saved page, and the job is within its limits. A finding that fails the check is left out of the report.

## What you get

A web app and an API. Each finished report has:

- a summary, a section for each part of the question, and a conclusion
- numbered citations that lead to the pages used
- both sides, when sources disagree
- a list of what could not be answered
- further reading, with a short note on each page, when time and budget allow
- the estimated model cost

Here is a shortened sample from the free demo. The rail service is made up:

```text
# What does the rail notice confirm?

## Findings
- Service stopped on May 3. [1]
  - The cause was not established.

## Limits
- Evidence did not establish an answer to: Why did service stop?

## Sources
1. Rail service notice (https://rail.example/service-notice)
```

The report answers only what its source supports, and says what is missing.

## Architecture

Research can take up to three minutes, which is too long to keep a web request open. So the work is split between two programs:

- The **API** accepts the question, saves it as a job, and replies right away with a job ID.
- A **worker** picks up the job in the background and does the research.

They never call each other. They share a PostgreSQL database, which is also the job queue.

```mermaid
flowchart TD
    Person([Person]) --> UI["Web app<br/>(Streamlit)"]
    Program([Another program]) --> API
    UI -->|sign in| KC["Sign-in service<br/>(Keycloak)"]
    UI -->|questions and reports| API["API<br/>(FastAPI)"]
    API -->|check sign-in keys| KC
    API -->|count requests| Redis[("Redis")]
    API -->|save job, read report| DB[("PostgreSQL<br/>jobs, evidence, reports")]
    Worker["Research worker<br/>(LangGraph)"] -->|claim job, save progress| DB
    Worker -->|find pages| Tavily["Tavily search"]
    Worker -->|read pages| Web["Public web pages"]
    Worker -->|plan, judge, write| Gateway["Cloudflare AI Gateway"]
    Gateway -->|first choice| OpenAI["OpenAI"]
    Gateway -->|backup| XAI["xAI"]
```

The API, worker, and web app live in one codebase and run as separate programs. You can start more workers to handle more jobs at once.

## How a question becomes a report

Take the question *"Does working from home make people more productive?"*

```mermaid
flowchart TD
    Q([Question]) --> A["1. Accept<br/>check the caller, save a job"]
    A --> P["2. Plan<br/>split into smaller questions"]
    P --> S["3. Search<br/>find pages for each one"]
    S --> E["4. Extract<br/>read pages, save excerpts"]
    E --> R{"5. Assess<br/>is this enough?"}
    R -->|"gaps left, and time remains"| S
    R -->|enough| W["6. Write<br/>draft findings with evidence IDs"]
    W --> V["7. Verify<br/>check each claim against its evidence"]
    V --> H{"Approval requested?"}
    H -->|no| D([Report saved])
    H -->|yes| O["Owner approves,<br/>edits, or rejects"]
    O -->|approve| D
    O -->|edit| W
    O -->|reject| X([No report published])
```

1. **Accept.** The API checks who is asking and how often. It saves the job and returns an ID.
2. **Plan.** The model splits the question into parts, such as "What do studies measure?" and "Does it depend on the job?". It suggests a search for each.
3. **Search.** Tavily returns links. Code removes repeats and unsafe addresses.
4. **Extract.** The worker reads the pages and saves short excerpts. Each excerpt gets an ID. This is the **evidence**.
5. **Assess.** The model rates the evidence and looks for gaps and conflicts. If something is missing, the job searches again, for up to three rounds in total.
6. **Write.** The model drafts findings. Each must name the evidence it relies on.
7. **Verify.** Each claim is compared with its own evidence. Claims without support are removed.

The job ends as `completed`, or as `partial` ("Done with gaps" in the web app) if some issue remains. A partial report is still readable and lists its gaps.

**Is this a team of AI agents?** No. It is one fixed workflow that calls a model in different roles, such as planner, evidence reviewer, writer, and checker. That makes it easier to limit, test, and restart.

## Components

Code paths are inside `src/agent_research/`.

| Component | What it does | Why it is there | Code |
|---|---|---|---|
| **Web app** | Ask, follow progress, approve drafts, read reports. Admins see queue health and cost. | Lets people use the system without code. It only talks to the API and the sign-in service. | `frontend/` |
| **API** | Checks callers, saves jobs, returns results | Replies fast and does not run research itself | `api/`, `main.py`, `deployment/` |
| **Worker** | Claims a job and runs it to the end | Keeps slow work away from the API | `workers/` |
| **Workflow** | Decides which research step runs next | Keeps the steps in one place that can be saved and resumed | `agent/` |
| **Run service** | Sets up one job: limits, budget, model, saved progress, final status | The best place to start reading the code | `research/services/run.py` |
| **Research records** | Defines plans, evidence, and reports, and stores them | Gives every part the same data rules | `research/`, `db/` |
| **Tools** | Web search and the page reader | The only ways a normal job reaches the web | `tools/` |
| **Model router** | Sends requests to OpenAI, then to xAI if needed | A provider outage does not have to stop a job | `llm/` |
| **Reliability** | Job queue, saved calls, retries, budget | Work and money are not lost in a crash | `reliability/` |
| **Guardrails** | Request limits, allowed tools, access checks | Treats callers, web pages, and model replies as untrusted | `guardrails/` |
| **Evaluation** | Scores reports against saved examples | Shows when a change makes reports worse | `evaluation/` |
| **Observability** | Traces and measurements, off by default | Helps find problems without recording private text | `observability/` |

**Outside services**

| Service | Used for |
|---|---|
| PostgreSQL | Everything that must last: jobs, the queue, progress, evidence, and reports |
| Redis | Counting requests for the rate limit, and nothing else |
| Keycloak | Sign-in and the admin role |
| Tavily | Web search |
| Cloudflare AI Gateway | One route to both model providers, OpenAI and xAI |

**Other folders:** `migrations/` holds database changes, `scripts/` holds demos and checks, `tests/` holds the tests, and `docs/` holds the longer guides.

## What happens when something fails

| Problem | Response |
|---|---|
| A worker crashes | Its claim on the job runs out. Another worker continues from the last saved step and reuses saved replies. |
| It is unclear whether a model call was charged | The job stops as `failed`, so it cannot pay twice. |
| A model provider is down | One retry, then the backup provider. |
| A page cannot be read | It is skipped, and the job continues. |
| Time or money is running out | The job stops searching and writes from what it has, where possible. |
| The same request is sent twice | The same job is returned, if the request reuses its `Idempotency-Key`. |

## Safety and limits

**Each job has hard limits.** Settings can lower them, but not raise them.

| Time | Model spend | Searches | Pages | Research rounds |
|---|---|---|---|---|
| 180 seconds | $0.50 | 15 | 30 | 3 |

**Main protections:**

- **Private by owner.** Asking for someone else's job returns "not found".
- **Web pages are data.** Text on a page cannot give the system new powers, even if it says "ignore your instructions".
- **No private networks.** The page reader opens public addresses only, and checks each redirect.
- **Clean logs.** Questions, prompts, page text, and keys are kept out of logs and traces.
- **Optional human approval.** A job can wait for its owner to approve the exact draft.

The [system design](docs/system-design.md#11-security) lists each risk and its protection.

## Try it

You need [Python 3.12+](https://www.python.org/downloads/), [uv](https://docs.astral.sh/uv/) (installs the packages), and [Docker](https://docs.docker.com/get-started/get-docker/). Commands use PowerShell. On macOS or Linux, write `export NAME='value'` in place of `$env:NAME = 'value'`.

| Option | Cost | Needs |
|---|---|---|
| [1. Demo in the terminal](#1-demo-in-the-terminal) | Free | Docker |
| [2. Web app with a sample report](#2-web-app-with-a-sample-report) | Free | Docker |
| [3. Web app with real research](#3-web-app-with-real-research) | Paid model calls, plus searches | Docker, and Tavily and Cloudflare accounts |

### 1. Demo in the terminal

Install the packages and start a test database. The database name must be exactly `agent_research_test`.

```powershell
uv sync --locked
docker run -d --name agent-research-test-db -e POSTGRES_USER=agent_research -e POSTGRES_PASSWORD=local_dev_only -e POSTGRES_DB=agent_research_test -p 127.0.0.1:55433:5432 postgres:17-alpine
$env:AGENT_RESEARCH_TEST_DATABASE_URL = 'postgresql+psycopg://agent_research:local_dev_only@127.0.0.1:55433/agent_research_test'
```

Wait a few seconds for the database, then run a demo. All replies are fixed, so there are no keys and no charges.

```powershell
uv run --locked --no-sync python -m scripts.run_research_offline --case rail-notice
```

It prints the sample report shown above. Other demos:

| Command, after `uv run --locked --no-sync python -m` | Shows |
|---|---|
| `scripts.run_research_offline --case rail-follow-up` | A second search that fills a gap |
| `scripts.run_research_offline --case rail-conflict` | Two sources that disagree |
| `scripts.run_recovery_offline` | A worker that stops, and another that finishes the job |
| `scripts.run_approval_offline` | An owner editing and approving a draft |

### 2. Web app with a sample report

This also starts the sign-in service, API, and worker. Keep the database from option 1 running, and use the same terminal.

```powershell
uv sync --locked --group frontend
docker run -d --name agent-research-test-redis -p 127.0.0.1:56379:6379 redis:7.4-alpine
$env:AGENT_RESEARCH_TEST_REDIS_URL = 'redis://127.0.0.1:56379/0'
uv run --locked --no-sync python -m scripts.run_frontend_local
```

The first start can take a few minutes. Open <http://localhost:8501> and sign in with a test account from [`scripts/fixtures/frontend-realm.json`](scripts/fixtures/frontend-realm.json). Every question returns the same sample report. Press `Ctrl+C` to stop. The sample data is then deleted.

### 3. Web app with real research

**This spends money.** Each question can use up to $0.50 of model calls, plus Tavily searches.

1. In Cloudflare, create an AI Gateway and store your OpenAI and xAI keys in it. Create an API token that can only run that gateway. See the [Cloudflare guide](https://developers.cloudflare.com/ai-gateway/usage/rest-api/).
2. Get a [Tavily](https://tavily.com/) API key.
3. Copy `.env.example` to `.env`. Fill in the Tavily key and the main Cloudflare settings. Git ignores `.env`, so your keys stay out of commits.
4. With Redis from option 2 running, start the app:

```powershell
uv sync --locked --group frontend --group worker
uv run --locked --no-sync python -m scripts.run_frontend_local --live
```

Live reports are kept in the Docker volume `agent-research-frontend-data`. They stay after a restart, but there is no backup.

This is a local setup with test accounts. For a real deployment, follow the [operations guide](docs/operations.md).

## Use the API

Every request except the health checks needs a sign-in token.

| Request | What it does |
|---|---|
| `POST /api/v1/research` | Start a research job |
| `GET /api/v1/research` | List your jobs |
| `GET /api/v1/research/{job_id}` | Show status, progress, and model cost |
| `GET /api/v1/research/{job_id}/report` | Get the report, sources, and citations |
| `POST /api/v1/research/{job_id}/cancel` | Ask a job to stop |
| `GET /api/v1/research/{job_id}/draft` | Read a draft that is waiting for approval |
| `POST /api/v1/research/{job_id}/review` | Approve, edit, or reject that draft |
| `POST /api/v1/questions` | Answer a simple question directly, or start a job |
| `GET /health/live`, `GET /health/ready` | Check the service and its database |

To start a job, send an `Idempotency-Key` header (any unique text, reused only when you retry the same request) and a body like this:

```json
{
  "query": "Does working from home make people more productive?",
  "max_iterations": 2,
  "require_approval": false
}
```

You get a job ID with status `202`. Check the job until it finishes, then fetch the report. While the API is running, `/docs` lists every field.

## Settings

Settings are environment variables that start with `AGENT_RESEARCH_`. [`.env.example`](.env.example) lists the main ones. Three switches change how the system behaves:

| Setting | Default | When on |
|---|---|---|
| `AGENT_RESEARCH_APPROVAL_REQUESTS_ENABLED` | On | Jobs can ask for the owner's approval before publishing |
| `AGENT_RESEARCH_DIRECT_ANSWERS_ENABLED` | Off | `/api/v1/questions` can answer simple questions with one model call and no job |
| `AGENT_RESEARCH_RESEARCH_ACTIONS_ENABLED` | Off | The model picks one checked action at a time, in place of the fixed search and extract steps |

## Tests and quality checks

None of these call paid services.

```powershell
# Fast tests. No database needed
uv run --locked --no-sync pytest -q tests/unit

# Database tests. Set the test database address first, or they are skipped
uv run --locked --no-sync pytest -q tests/integration

# Report quality against 10 saved examples
uv run --locked --no-sync python -m scripts.run_evaluation_offline --profile fast

# Types
uv run --locked --no-sync pyrefly check src/agent_research scripts
```

Some tests also need the packages from `--group worker`, `--group frontend`, and `--group evaluation`, or a Redis address. Read the skip count, because a run with skipped tests still looks green. The quality checks score fixed examples. They catch a change that makes the code worse, but do not measure a live model.

## Known limits

- It reads ordinary web pages. PDFs and pages that need JavaScript are skipped or read poorly.
- It remembers nothing between jobs. Asking again repeats the work and the cost.
- Progress is checked by asking the API. There is no live stream.
- Approved reports cannot be emailed yet.
- The shown cost is an estimate from token counts and list prices. Searches are not included.
- Citations show where a claim came from. The source itself can still be wrong, so check anything important.

## Learn more

| Read | For |
|---|---|
| [System design](docs/system-design.md) | The full design: workflow, database, job states, recovery, security, and evaluation |
| [Operations guide](docs/operations.md) | Deployment, sign-in setup, monitoring, upgrades, and going back a release |
| [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md) | Working rules for contributors and coding assistants |

## Words used here

| Word | Meaning |
|---|---|
| Job | One research question and all the work done for it |
| Worker | A background program that runs jobs |
| Evidence | A short excerpt saved from a page, with its own ID |
| Citation | A link from a finding to its evidence and source |
| Checkpoint | Saved progress that lets another worker continue a job |
| Token (model) | A small piece of text. Model providers charge by the token. |
| Rate limit | How many requests one person can send in a minute |
