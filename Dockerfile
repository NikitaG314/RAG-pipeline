FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev

COPY rag/ ./rag/
COPY evaluation/ ./evaluation/
COPY knowledge-base/ ./knowledge-base/
COPY web/ ./web/
COPY server.py entrypoint.py ./

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "python", "entrypoint.py"]
