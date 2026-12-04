FROM python:3.12.12-slim-bookworm AS base

COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# dependency layer first so code changes don't reinstall everything
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# train the classifier at build time so the image is self-contained
RUN python -m voiceguard train


FROM base AS test
RUN uv sync --frozen
COPY tests ./tests
CMD ["pytest", "-q"]


FROM base AS app
EXPOSE 8000
ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["run", "--calls", "100000", "--out", "/app/out"]
