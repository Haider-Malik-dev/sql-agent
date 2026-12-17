FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SQLAGENT_DB=/app/data/shop.db \
    SQLAGENT_TRACE_FILE=/app/traces/runs.jsonl

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/traces \
    && chown -R app:app /app
USER app

# Bake the demo database into the image; mount your own file over it to query real data.
RUN sqlagent seed

EXPOSE 8000
CMD ["uvicorn", "sqlagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
