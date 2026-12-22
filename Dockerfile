ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.13
FROM ${UV_IMAGE} AS uv
FROM ${PYTHON_IMAGE} AS build
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
ARG UV_OFFLINE=0
RUN --mount=type=cache,id=agent-research-uv,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

FROM build AS worker-build
RUN --mount=type=cache,id=agent-research-uv,target=/root/.cache/uv uv sync --locked --no-dev --group worker --no-editable

FROM ${PYTHON_IMAGE} AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
USER 10001:10001

FROM runtime AS api
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "agent_research.deployment.api:create_service", "--factory", "--host", "0.0.0.0", "--no-access-log"]

FROM runtime AS worker
COPY --from=worker-build /app/.venv /app/.venv
CMD ["python", "-m", "agent_research.workers"]
