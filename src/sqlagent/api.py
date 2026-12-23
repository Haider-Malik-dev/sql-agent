from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from sqlagent.agent import SQLAgent
from sqlagent.config import Settings
from sqlagent.db import Database, DatabaseError
from sqlagent.llm import ClaudeClient, LLMError
from sqlagent.tools import ToolBox
from sqlagent.trace import RunResult

load_dotenv()

app = FastAPI(title="sql-agent", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    max_steps: int | None = Field(default=None, gt=0, le=30)


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache
def _default_llm() -> ClaudeClient:
    settings = get_settings()
    return ClaudeClient(
        model=settings.model, effort=settings.effort, max_tokens=settings.max_tokens
    )


def get_llm() -> ClaudeClient:
    # Created on first use so /health works without an API key configured.
    try:
        return _default_llm()
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


SettingsDep = Annotated[Settings, Depends(get_settings)]


@app.get("/health")
def health(settings: SettingsDep) -> JSONResponse:
    try:
        with Database(settings.db_path) as db:
            tables = db.list_tables()
    except DatabaseError as e:
        return JSONResponse({"status": "unavailable", "detail": str(e)}, status_code=503)
    return JSONResponse({"status": "ok", "tables": len(tables), "model": settings.model})


@app.post("/ask")
def ask(
    request: AskRequest,
    settings: SettingsDep,
    llm: Annotated[ClaudeClient, Depends(get_llm)],
) -> RunResult:
    # Sync endpoint: FastAPI runs it in a worker thread, and each request gets its own
    # SQLite connection and a fresh agent with no shared history.
    try:
        db = Database(settings.db_path, settings.max_rows, settings.query_timeout_s)
    except DatabaseError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    with db:
        agent = SQLAgent(
            llm,
            ToolBox(db, sample_rows=settings.sample_rows, pii_columns=settings.pii_columns),
            max_steps=request.max_steps or settings.max_steps,
            trace_path=settings.trace_path,
        )
        result = agent.ask(request.question)

    if result.status == "error":
        raise HTTPException(status_code=502, detail=result.error)
    return result
