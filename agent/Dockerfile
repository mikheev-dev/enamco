FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    DROP_ZONE_DIR=/app/drop-zone \
    OUTPUT_DIR=/app/output

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Stays with the default user: on Linux a bind-mounted output directory belongs to the host
# user and is often not writable for another uid.

# Python directly and in exec form, so that SIGTERM from `docker stop` reaches it.
CMD ["/app/.venv/bin/python", "-m", "expense_agent"]
