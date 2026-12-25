# Working on this research agent

## Follow the engineering blueprint

- Use `implementations/BLUEPRINT.txt` as the implementation contract. Follow its nine phases in order. See `implementations/PLAN.md` and `implementations/DESIGN.md` for how it maps to this repo.
- Build one modular codebase under `src/agent_research/`. Use FastAPI and a separate worker process. Use one LangGraph research workflow with subquestions and evidence. The user added a Streamlit frontend on 2026-12-25. It calls the API like any other caller and signs people in with OAuth.
- Use OpenAI first. Keep the secondary provider behind the model interface. Use Tavily for search, HTTPX and Trafilatura for extraction, PostgreSQL for business records and separate graph checkpoints, and Redis for rate limits.
- Write new tests in pytest. Use DeepEval for quality, DeepTeam for defensive checks, and Langfuse and OpenTelemetry for tracing and metrics. Use Docker and GitHub Actions for release work. Introduce tools in their planned phase.
- The prototype and its archived phase notes are reuse references. Replace behavior that conflicts with the blueprint in the phase that owns it. Keep working tests for behavior that still belongs in agent-research.

## Plan before writing code

- Keep the main plan, high-level design, and all progress tracking under `implementations/`.
- Give each phase its own folder. Use `STATUS.md` for planned work, work in progress, completed work, and test results.
- Write the low-level design in `DESIGN.md` inside the phase folder before changing code for that phase.
- Cover inputs, outputs, code changes, failure cases, and the tests you will write first.
- Plan guardrails and evaluation from Phase 1. For each phase, record the rules the agent must follow, the example cases, and what counts as a pass before coding.
- Treat tools named in the blueprint as approved. Ask before choosing a tool, model, vendor, or hosting service that it leaves open. Record the decision in the phase folder. Confirm paid or hosted runs separately.
- Start safe local logging in Phase 1. Keep local checks runnable with tracing off. Keep keys and sensitive text out of traces and logs.
- Start code changes only when the user asks to begin that phase.

## Keep each phase runnable

- Give each phase a runnable example and its own test checks. Include the exact commands and expected results in its folder.
- Each phase can build on the current working code. It must run and pass without features from any later phase.
- Use fixed test replies for outside services in local tests. Keep any approved live checks separate.
- Run the new checks and earlier checks before marking a phase done. Record the results in its phase folder.

## Write tests first

1. Write a test for the agreed behavior. Run it and confirm it fails for the reason you expect.
2. Write the code that makes it pass. Run the same test again.
3. Improve the code as needed and run the wider set of tests.

Keep the original test and its expected result. Never edit a test to make failing code pass. If the user changes the agreed behavior, record that change before updating the test.

Commit small, working changes regularly. Record the failing and passing test runs in the phase notes. Keep `implementations/` ignored by Git. Commit code and tests together in working steps. Keep real keys and `.env` files out of commits.

## Talk to the user

- Lead with the short answer. Use everyday words and short sentences.
- Explain needed technical terms in brackets. Give a small example when it helps.
- Use bullets and blank lines to make steps easy to follow. State uncertainty plainly.
- Write normal code. Add short comments where they help explain what the code does.
- For a non-trivial Bash command, describe what it does and why in two short sentences. Use a short label for a simple command.
