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

# The frontend gets only its own packages, so it has no database or model code.
FROM build AS frontend-build
RUN --mount=type=cache,id=agent-research-uv,target=/root/.cache/uv rm -rf .venv && uv sync --locked --only-group frontend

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

FROM runtime AS frontend
ENV PYTHONPATH=/app/src HOME=/tmp
COPY --from=frontend-build /app/.venv /app/.venv
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY src/agent_research/__init__.py ./src/agent_research/__init__.py
COPY src/agent_research/frontend ./src/agent_research/frontend
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/agent_research/frontend/app.py", "--server.address", "0.0.0.0"]
