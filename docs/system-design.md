# System design

This service takes a research question and returns a report in which every finding points to saved evidence.

A caller sends a question and gets a job ID. A separate worker searches the web, reads pages, checks the evidence, and writes the report. The caller polls for the result.

**Three ideas shape the design:**

1. **The model suggests and the app decides.** Code checks every tool choice, evidence ID, quote, and limit.
2. **Work survives a crash.** Progress is saved in PostgreSQL, so another worker can continue a job.
3. **Limits are fixed before work starts.** Time, money, searches, and pages all have hard caps.

**Contents:** [Full flow](#1-full-flow) · [Parts](#2-parts-of-the-system) · [API](#3-api) · [Workflow](#4-langgraph-workflow) · [Agents](#5-agents-and-orchestration) · [States](#6-states) · [Database](#7-database) · [Memory](#8-memory) · [Retry and fallback](#9-retry-fallback-and-recovery) · [Limits](#10-limits-and-budget) · [Security](#11-security) · [Evaluation](#12-evaluation) · [Monitoring](#13-monitoring) · [Deployment](#14-deployment) · [Known limits](#15-known-limits)

## What is on by default

| Feature | Default | Setting |
|---|---|---|
| Research jobs with the search workflow | On | None |
| Approval requests | On | `AGENT_RESEARCH_APPROVAL_REQUESTS_ENABLED` |
| Direct answers without a job | Off | `AGENT_RESEARCH_DIRECT_ANSWERS_ENABLED` |
| Research actions (one checked tool per turn) | Off | `AGENT_RESEARCH_RESEARCH_ACTIONS_ENABLED` |
| Sending reports by email | Not available | No email provider is set up. Only a local test sender exists. |
| Internal documents | Not available | Only a test reader exists. |

## 1. Full flow

Dashed boxes are off or not set up in production by default.

```mermaid
flowchart TD
    Caller([Caller sends a question]) --> Guard["Check sign-in, body size,<br/>and rate limit"]
    Guard --> Kind{"Can it be answered<br/>directly?"}
    Kind -->|"Yes, and the feature is on"| Direct["One model call,<br/>no job"]
    Direct --> Answer([200 with answer])
    Direct -.->|Not safe to answer| Save
    Kind -->|No| Save["Save the job once per<br/>Idempotency-Key"]
    Save --> Accepted([202 with job ID])
    Save --> DB[(PostgreSQL)]

    subgraph Work["Research worker"]
        Claim["Claim the job<br/>with a 60 second lease"] --> Plan["Plan subquestions<br/>and search queries"]
        Plan -->|"Version 2 (default)"| Search["Search, read pages,<br/>save evidence"]
        Plan -->|Version 3| Act["Choose and run one<br/>checked tool per turn"]
        Search --> Assess["Assess evidence<br/>and find gaps"]
        Act --> Assess
        Assess -->|"Gaps left: back to search or tools"| Again["Next round,<br/>within limits"]
        Assess -->|Enough evidence| Write["Write a draft<br/>with evidence IDs"]
        Write --> Verify["Verify every claim<br/>against saved sentences"]
    end

    DB --> Claim
    Verify --> Need{Approval needed?}
    Need -->|No| Final["Save the report as<br/>completed or partial"]
    Need -->|Yes| Wait["Save the draft and wait.<br/>No worker is held."]
    Wait -->|Approve| Final
    Wait -->|Edit| Redo["Queue again at the<br/>writing step, up to 3 times"]
    Wait -->|Reject| Rejected([rejected])
    Wait -->|7 days pass| Expired([expired])
    Final --> Read([Caller reads the report])
    Final -->|Recipient set| Deliver["Send at most once"]

    classDef off stroke-dasharray: 5 5
    class Direct,Act,Deliver off
```

In version 3, a failed check can also send the job back to rewrite rejected claims, or to research a question that is still unanswered.

After every step, the worker saves a checkpoint. If it stops, another worker continues from there. See [Retry, fallback, and recovery](#9-retry-fallback-and-recovery).

## 2. Parts of the system

```mermaid
flowchart LR
    Person([Person]) --> UI[Streamlit frontend]
    UI -->|Sign in with OAuth| KC
    UI -->|The person's token| API
    Caller([Other caller]) --> API[FastAPI service]
    API -->|Check token| KC[Keycloak keys]
    API -->|Count requests| Redis[(Redis)]
    API -->|Jobs and reports| PG[(PostgreSQL)]
    Worker[Research worker] -->|Claims, progress, results| PG
    Worker --> Tavily[Tavily search]
    Worker --> Web[Public web pages]
    Worker --> CF[Cloudflare AI Gateway]
    API -.->|Direct answers| CF
    CF --> OpenAI[OpenAI, first]
    CF --> XAI[xAI, backup]
    Delivery[Delivery worker, not set up] -.-> PG
    API -.-> OT[OpenTelemetry and Langfuse]
    Worker -.-> OT
```

| Part | Job | Main code |
|---|---|---|
| Frontend | Screens for research, approval, and admins. It can reach only the API and Keycloak. | `frontend/` |
| API | Checks callers, saves jobs, returns results. It does no research. | `api/`, `main.py`, `deployment/api.py` |
| Research worker | Claims one job at a time and runs the workflow | `workers/postgres.py`, `research/services/run.py` |
| Delivery worker | Sends approved reports. Not started in production. | `workers/delivery.py` |
| PostgreSQL | Holds jobs, evidence, reports, progress, and the job queue | `db/`, `reliability/journal.py` |
| Redis | Holds rate limit counters only | `guardrails/rate_limit.py` |

PostgreSQL is also the queue. A job and its queue entry are therefore saved together, so a job cannot be accepted and then lost.

## 3. API

Every endpoint except health needs a bearer token. A job that belongs to someone else returns `404`, the same as one that does not exist.

| Method and path | What it does | Main replies |
|---|---|---|
| `POST /api/v1/research` | Queue a research job | `202`, `409`, `422`, `429` |
| `POST /api/v1/questions` | Answer directly, or queue a job | `200` or `202`, `409`, `422`, `429` |
| `GET /api/v1/research` | List the caller's jobs, with page, status, and date filters | `200` |
| `GET /api/v1/research/{job_id}` | Show status, stage, and progress | `200`, `404` |
| `GET /api/v1/research/{job_id}/report` | Return the report, sources, and citations | `200`, `403`, `404` |
| `GET /api/v1/research/{job_id}/draft` | Return the latest draft for approval | `200`, `403`, `404` |
| `POST /api/v1/research/{job_id}/review` | Approve, request edits, or reject | `200`, `403`, `404`, `409` |
| `POST /api/v1/research/{job_id}/cancel` | Ask for the job to stop | `202`, `404` |
| `GET /api/v1/me` | Say whether the caller is an admin and which features are on | `200` |
| `GET /api/v1/admin/overview` | Job counts, queue, provider state, and cost. No questions or users. | `200`, `403` |
| `GET /health/live` | Is the process running? | `200` |
| `GET /health/ready` | Is the database ready and on the right schema? | `200`, `503` |

The older `/research/jobs` paths still work but are hidden from the API schema.

**Sending the same request twice.** Both `POST` endpoints that create jobs need an `Idempotency-Key` header. The same key and request return the same job. The same key with a different request returns `409`.

**Direct answers.** A question goes straight to research if it asks for deep research or contains words such as "latest", "price", "source", or "our policy". Otherwise one model call may answer it. The answer is dropped, and a job is queued, if the model marks it as time-sensitive, disputed, unclear, or in need of sources. Money already spent moves with the job.

## 4. LangGraph workflow

There is one graph, defined in `agent/graph.py`. It has two shapes. A new job picks its shape from the settings, and a resumed job keeps the one it started with.

### Search workflow (version 2, the default)

```mermaid
flowchart LR
    S([Start]) --> plan --> search --> extract --> assess
    assess -->|new queries| search
    assess -->|has evidence| synthesize --> verify --> E([End])
    assess -->|no evidence| verify
```

### Action workflow (version 3, off by default)

```mermaid
flowchart LR
    S([Start]) --> plan --> act
    act -->|next action| act
    act -->|new evidence| assess
    act -->|finished| synthesize
    assess -->|gaps| act
    assess -->|enough| synthesize
    synthesize --> verify
    verify -->|rejected claims| synthesize
    verify -->|unanswered question| act
    verify -->|finished| E([End])
```

To keep the picture simple, it leaves out one path: with no evidence, `act` and `assess` go straight to `verify`.

| Step | What it does | What the code enforces |
|---|---|---|
| `plan` | Splits the question into subquestions and queries | At least one usable query |
| `search` | Runs queries, removes repeats and unsafe links | Search cap |
| `extract` | Reads pages and saves short excerpts as evidence | Only pages that came from a search, page cap |
| `act` | Runs one tool per turn: `search`, `read_page`, `read_document`, or `calculate` | Tool allowlist, no repeats, 8 turns. Calculations use only numbers already in the question or evidence. |
| `assess` | Rates evidence, finds conflicts and gaps | Conflicts need exact quotes from different sources |
| `synthesize` | Writes findings with evidence IDs | Money is held back for the final check |
| `verify` | Checks each claim against sentences from its own evidence | Unsupported claims are removed |

If the action workflow makes several drafts, it keeps the best checked one. A failed revision cannot replace a better report.

## 5. Agents and orchestration

**This is not a multi-agent system.** It is one workflow that calls models in separate roles. Roles do not talk to each other or start other agents. They pass data only through the saved graph state.

| Role | Reply type | Used in |
|---|---|---|
| Question router | `QuestionReply` | Before a job, when direct answers are on |
| Planner | `ResearchPlan` | `plan` |
| Action chooser | `ActionProposal` | `act` |
| Evidence reviewer | `EvidenceReview` | `assess` |
| Gap finder | `FollowUp` | `assess`, search workflow |
| Writer | `ReportDraft` | `synthesize` |
| Final reviewer | `ClaimReviews` | `verify` |

The final reviewer can use its own model, so the writer does not have to mark its own work.

**Who controls what:**

- **LangGraph** picks the next step from fields in the state.
- **`research/services/run.py`** sets up limits, budget, model routes, saved-call replay, and the final status.
- **`ExecutionJournal`** decides which worker owns a job.

**Why one workflow?** Steps mostly depend on each other, and one shared budget is easier to enforce. It is also easier to replay after a crash. Separate agents would make sense if subquestions needed to run in parallel at a larger scale. Each would then need its own budget share and saved progress.

## 6. States

### Job status

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> running: worker claims it
    queued --> canceled
    running --> completed: no issues
    running --> partial: issues remain
    running --> failed
    running --> timed_out
    running --> canceled
    running --> awaiting_approval: approval needed
    awaiting_approval --> running: edits requested
    awaiting_approval --> completed: approved
    awaiting_approval --> partial: approved with issues
    awaiting_approval --> rejected
    awaiting_approval --> canceled
    awaiting_approval --> expired: after 7 days
    completed --> [*]
    partial --> [*]
    failed --> [*]
    timed_out --> [*]
    canceled --> [*]
    rejected --> [*]
    expired --> [*]
```

Canceling a queued or running job sets a flag. A worker then closes the job, so the status may take a moment to change. A waiting job is canceled right away.

Time spent waiting for approval does not count as working time.

### Delivery status

```mermaid
stateDiagram-v2
    [*] --> pending: report approved
    pending --> sending: worker claims it
    pending --> canceled: owner cancels
    sending --> sent: receipt saved
    sending --> failed: sender refused
    sending --> held: result unclear
    held --> sent: late receipt arrives
```

`held` means a person must look. The system never resends when it cannot tell whether a message went out.

### Graph state

`ResearchState` in `agent/state.py` is the data passed between steps.

| Group | Fields |
|---|---|
| Identity | `job_id`, `execution_id`, `format_version`, `request` |
| Research | `plan`, `queries`, `hits`, `evidence`, `coverage`, `disagreements` |
| Report | `draft`, `report`, `checked_report`, `rejected_findings`, `issues` |
| Control | `next_step`, `actions`, `reviews`, `revisions`, `sequence` |
| Approval | `edit`, `base_issues` |
| Restart | `runtime`: budget, counters, and ratings held outside the graph |

## 7. Database

```mermaid
erDiagram
    direction LR
    users ||--o{ oidc_identities : "signs in with"
    users ||--o{ research_jobs : owns
    research_jobs ||--o| research_runs : "runs as"
    research_jobs ||--o{ research_plans : has
    research_plans ||--o{ search_queries : has
    research_jobs ||--o{ sources : has
    sources ||--o{ evidence : supplies
    research_jobs ||--o{ research_reports : has
    research_reports ||--o{ report_citations : has
    evidence ||--o{ report_citations : "cited by"
    research_jobs ||--o{ llm_usage : records
    research_runs ||--o{ research_run_steps : "saves results"
    research_runs ||--o{ research_run_attempts : "saves model calls"
    research_runs ||--o{ graph_checkpoints : "saves progress"
    research_runs ||--o{ graph_checkpoint_writes : "saves step writes"
    research_runs ||--o{ report_reviews : "waits for"
    research_runs ||--o| report_deliveries : "sends as"
```

| Tables | Purpose |
|---|---|
| `users`, `oidc_identities` | Link a Keycloak identity to a local user |
| `research_jobs`, `research_plans`, `search_queries` | The request, its status, the plan, and searches |
| `sources`, `evidence` | Page text and the excerpts used |
| `research_reports`, `report_citations` | Report versions and their links to evidence |
| `llm_usage` | Tokens and cost for each model call |
| `research_runs` | The queue: owner, lease, deadline, cancel flag, and current stage |
| `research_run_steps`, `research_run_attempts` | Saved results and money held, used for replay |
| `graph_checkpoints`, `graph_checkpoint_writes` | LangGraph progress |
| `report_reviews`, `report_deliveries` | Draft versions, decisions, and sends |
| `provider_breakers` | Which model providers are paused. Shared by all workers. |
| `evaluation_runs`, `evaluation_results` | Saved quality scores |

**Rules the database enforces:**

- One job per owner and `Idempotency-Key`.
- A citation can only point to evidence from the same job.
- One delivery per run.

Migrations are in `migrations/versions/`. They only add to the schema, which allows a [safe return to the older release](operations.md#return-to-the-older-release).

## 8. Memory

The system remembers within a job. It does not carry knowledge from one job to the next.

| Memory | Where | How long |
|---|---|---|
| Working memory: plan, evidence, draft, issues | Graph state | One job |
| Progress memory | `graph_checkpoints` | Kept with the job, used to resume |
| Call memory: search, page, and model replies | `research_run_steps`, `research_run_attempts` | Kept with the job, used for replay |
| Action memory: what was tried and how it ended | `actions` in the graph state | One job |
| Records: sources, evidence, reports | Business tables | Kept after the job ends |

There is no chat history, user profile, vector database, or reuse of old reports. This keeps users' data apart and avoids treating old findings as current. The code does not delete old data on a schedule.

## 9. Retry, fallback, and recovery

### When a model call fails

```mermaid
flowchart TD
    Call[Call OpenAI] --> OK{Result}
    OK -->|Valid reply| Done([Use it])
    OK -->|Reply has the wrong shape| Repair["Ask once more with<br/>a correction hint"]
    OK -->|Rate limit, timeout,<br/>or temporary error| Retry["Wait briefly,<br/>retry once"]
    OK -->|Quota used up<br/>or provider paused| Backup
    OK -->|Sign-in error, refusal,<br/>or no budget| Stop([Stop this call])
    Repair -->|Valid| Done
    Repair -->|Provider trouble| Backup
    Repair -->|Still wrong| Stop
    Retry -->|Valid| Done
    Retry -->|Fails the same way| Backup[Call xAI once]
    Backup -->|Valid| Done
    Backup -->|Fails| Stop
```

- **At most three calls** are made for one request, and every one counts against the job's budget.
- **Provider pause (circuit breaker).** After 3 temporary failures, a provider is paused for 30 seconds. One test call then decides whether it is back.
- **A separate final review model has no retry or backup.** If it fails, unchecked claims are not published.

### Other failures

| Failure | What happens |
|---|---|
| Search or page has a temporary error | One retry, if time and the cap allow |
| One page cannot be read | Skip it, note the issue, carry on |
| Every search fails | The job is `failed` |
| Evidence review fails | Continue, with an issue on the report |
| Budget runs out before writing | Finish with what can be checked, usually `partial` |
| Working time runs out | The job is `timed_out` |
| Redis is down | New submissions get `503`. The limit is never skipped. |
| Database is down | The worker waits and tries again. The job resumes later. |

### When a worker crashes

```mermaid
sequenceDiagram
    participant A as Worker A
    participant DB as PostgreSQL
    participant P as Provider
    participant B as Worker B
    A->>DB: Claim job (claim 1, 60 second lease)
    A->>DB: Hold money for a model call
    A->>P: Call model
    P-->>A: Reply
    A->>DB: Save reply
    Note over A: Worker stops
    Note over DB: Lease runs out
    B->>DB: Claim same job (claim 2)
    B->>DB: Load last checkpoint
    B->>DB: Ask for the same call
    DB-->>B: Saved reply, no second charge
    B->>P: Continue with new calls
    A--xDB: Late write from claim 1 is refused
```

If a worker stops after sending a model call but before saving the reply, nobody can know whether it was charged. The job then ends as `failed` with `model_attempt_uncertain`, so it cannot pay twice.

Saved calls are found by their position in the run. Changing the order of calls in a step can therefore break jobs in progress. The `format_version` field protects older jobs from this.

## 10. Limits and budget

| Limit | Maximum |
|---|---|
| Question length | 5,000 characters |
| Request body | 64 KB |
| New requests | 10 per minute for each user (default) |
| Working time | 180 seconds |
| Model spend | $0.50 per job |
| Searches and page reads | 15 and 30 |
| Research rounds | 3 |
| Action turns and automatic revisions | 8 and 2 |
| Owner edit rounds | 3 |
| Wait for approval | 7 days |
| Page size, redirects, and time | 2 MB, 3, and 10 seconds |

Settings can lower the time, spend, search, page, and round limits, but cannot raise them.

Before each model call, the app holds the highest expected cost. If that would pass the limit, the call is not made. Holds are not released when a call costs less, so the spend estimate stays on the safe side.

**Full reports.** The writer marks each finding as part of the answer, the detail for one subquestion, or the conclusion. The app builds the summary, sections, and conclusion only from findings that passed the claim check. This call may write up to 3,600 tokens and take up to 60 seconds. It is off when a separate final-review model is set, because that model accepts less text.

**Reading pages.** New jobs read up to five pages at the same time. Only the downloads run in threads. The saved call numbers are given out in page order first, so a restarted job finds each page under the same number. Round 1 uses at most two thirds of the page limit when more rounds are allowed.

**Claim checks and disputes.** Claims are checked in groups of six to nine, and a skipped claim gets one more look. A dispute holds back findings only when its quotes share topic words. Any other dispute is shown to the reader, and the checked findings stay.

**Further reading.** After the report is final, one call picks up to eight pages worth opening and writes a short summary of each. A second call checks the summaries. A refused summary, or one in the wrong language, is left out and the link stays. The list is skipped when time or budget is short.

**Time for the report.** A job stops reading pages or choosing actions when 90 of its 180 seconds are left, and starts another round only with more than 105 left. It then writes from the evidence it has, and the report is marked `partial`.

**Depth.** In the frontend, Quick searches once, Standard up to twice, and Deep up to three times. API callers set `max_iterations`.

## 11. Security

| Risk | Protection |
|---|---|
| Unknown caller | Keycloak token with checked signature, issuer, audience, and expiry. The identity must also be linked to a local user. |
| Reading another user's job | Every store call takes the owner's ID. Other people's jobs return `404`. |
| Someone opens the admin page without the role | The API checks the `admin` role in the signed token. Hiding the page is only for comfort. |
| Report text tries to add links or images to the page | The frontend shows it as plain text. Only `http` and `https` source links open. |
| Too many or too large requests | Redis rate limit, body limit, and fixed caps on each job |
| A web page gives the model instructions (prompt injection) | Page text is sent as data, apart from instructions. Known attack phrases are removed. The model has no tool that can send or approve anything. |
| The model asks for an unsafe tool | Only four tools exist, and each input is checked before it runs |
| A link points to a private network (SSRF) | Only public addresses are allowed. The app connects to the address it checked and checks each redirect again. |
| Invented facts or citations | Evidence IDs and quotes must match saved text, or the claim is removed |
| Access to a document is taken away | Access is checked again before steps, reports, drafts, approvals, edits, and sends. If unsure, the answer is no. |
| A report sent without consent or twice | A person must approve that exact draft. Each run has one delivery, and unclear sends are held. |
| Secrets in logs | Logs and traces use a fixed list of safe fields. They leave out prompts, replies, page text, and keys. |

Phrase matching will miss some prompt injection. The stronger protection is that page text cannot give the model new powers.

## 12. Evaluation

Checks use saved replies, so they are free and give the same result each time.

| Check | What it measures | Blocks a release? |
|---|---|---|
| Fast and full report checks (10 and 50 cases) | Report quality against saved scores | Yes |
| Workflow comparison (10 questions, both workflows) | Correct route, status, coverage, cost record, privacy, and approval | Yes, for broken rules or lower scores |
| Cost and call changes in that comparison | How much more or less work was done | No, report only |
| Workflow baseline | Whether the current workflow still behaves as recorded | Part of phase checks |
| Recovery tests | Whether a job survives a worker stopping | Yes |
| DeepEval and DeepTeam | Quality scoring and defensive checks | Local SDK tests only. Live scoring needs approval. |

**Scores for each report:**

- **Citation integrity:** do the evidence links exist?
- **Citation support:** does the cited text back the claim?
- **Supported claims:** what share of claims is backed?
- **Research coverage:** was each part of the question answered?
- **Research completeness:** are all expected findings or known gaps there?
- **Source quality:** were the expected good sources used?

**Latest comparison, with fixed replies and a fixed price of 1 cent per call:**

| Workflow | Coverage | Model calls | Cost |
|---|---|---|---|
| Search (default) | 78% | 44 | $0.44 |
| All new features | 100% | 76 | $0.76 |

These totals cover ten fixed questions. Some need documents or calculations, which the search workflow cannot use. They do not predict live quality or real prices.

## 13. Monitoring

- **Traces** follow a job from the API through each step to approval and delivery, using OpenTelemetry. Langfuse can receive model call details.
- **Health report** shows the queue, workers, and providers. Jobs waiting for approval are not counted as stuck.
- **If tracing fails, research continues.** Tracing is off by default.

See the [operations guide](operations.md) for alerts and commands.

## 14. Deployment

The API, worker, and frontend are separate Docker images built from one codebase. The frontend image has no database or model code. The API and worker wait until the database is on the expected migration. You can add workers without changing code, because each job is locked while it is claimed.

GitHub Actions runs the evaluation and release checks. New features are turned on one at a time. Before going back to an older release, a read-only check confirms that no job would be handled wrongly. The [operations guide](operations.md) has the steps.

## 15. Known limits

- **Sign-in is not renewed.** When the access token ends, the frontend asks the person to sign in again.
- **Callers must poll.** There is no webhook or live progress stream.
- **One worker process runs one job at a time.** Add workers to run more jobs at once.
- **Live quality is not proven by these checks.** They use saved replies.
- **Web pages only.** The page reader accepts HTML, so PDFs and pages that need JavaScript are skipped or read poorly.
- **Nothing is shared between jobs.** Asking the same question again with a new key repeats the work and the cost.
- **No automatic data removal.** Decide how long to keep page text and reports before wide use.
- **Email and internal documents need more work.** Each needs an approved provider and access rules first.
