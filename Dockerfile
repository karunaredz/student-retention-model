# The early-warning API in a container.
#
# Build:  docker build -t student-retention-model .
# Run:    docker run --rm -p 8000:8000 student-retention-model
# Open:   http://127.0.0.1:8000/docs

FROM python:3.12-slim

# git is needed to install the companion pipeline package from GitHub.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install the locked dependencies first, so this layer is cached
# when only the code changes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# The trained model and its metadata.
COPY models ./models

ENV SRM_MODEL_DIR=/app/models \
    PATH="/app/.venv/bin:$PATH"

# Run as a normal user, not root.
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "retention.api:app", "--host", "0.0.0.0", "--port", "8000"]
