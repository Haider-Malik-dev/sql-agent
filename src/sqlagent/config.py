from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from sqlagent.db import Database
from sqlagent.masking import DEFAULT_PII_COLUMNS, parse_column_rules
from sqlagent.tools import DEFAULT_MAX_CHARS, ToolBox

DEFAULT_MODEL = "claude-opus-5-5"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseModel):
    db_path: Path = Path("data/shop.db")
    model: str = DEFAULT_MODEL
    effort: Effort = "medium"
    max_tokens: int = Field(default=16_000, gt=0)
    max_steps: int = Field(default=12, gt=0)
    max_rows: int = Field(default=200, gt=0)
    max_result_chars: int = Field(default=DEFAULT_MAX_CHARS, ge=1_000)
    query_timeout_s: float = Field(default=5.0, gt=0)
    trace_path: Path | None = Path("traces/runs.jsonl")
    # Sample rows describe_table shows per table (0 turns them off), and the columns whose
    # values are masked in them.
    sample_rows: int = Field(default=3, ge=0, le=20)
    pii_columns: tuple[str, ...] = DEFAULT_PII_COLUMNS
    # Refuse queries that read those columns, instead of only masking them in the samples.
    block_pii: bool = False

    @field_validator("pii_columns", mode="before")
    @classmethod
    def _split_pii_columns(cls, value: object) -> object:
        if isinstance(value, str):
            value = [part for part in value.split(",") if part.strip()]
        return parse_column_rules(value) if isinstance(value, (list, tuple)) else value

    @classmethod
    def from_env(cls) -> Settings:
        env_names = {
            "db_path": "SQLAGENT_DB",
            "model": "LLM_MODEL",
            "effort": "LLM_EFFORT",
            "max_steps": "SQLAGENT_MAX_STEPS",
            "max_rows": "SQLAGENT_MAX_ROWS",
            "max_result_chars": "SQLAGENT_MAX_RESULT_CHARS",
            "query_timeout_s": "SQLAGENT_QUERY_TIMEOUT",
            "sample_rows": "SQLAGENT_SAMPLE_ROWS",
            "block_pii": "SQLAGENT_BLOCK_PII",
        }
        values: dict[str, object] = {
            field: os.environ[name] for field, name in env_names.items() if os.environ.get(name)
        }
        pii = os.environ.get("SQLAGENT_PII_COLUMNS")
        if pii is not None:
            # Set but empty means "mask nothing".
            values["pii_columns"] = pii
        trace = os.environ.get("SQLAGENT_TRACE_FILE")
        if trace is not None:
            # Set but empty means "don't write traces".
            values["trace_path"] = Path(trace) if trace else None
        return cls.model_validate(values)


def open_database(settings: Settings) -> Database:
    return Database(
        settings.db_path,
        settings.max_rows,
        settings.query_timeout_s,
        blocked_columns=settings.pii_columns if settings.block_pii else (),
    )


def build_toolbox(settings: Settings, db: Database) -> ToolBox:
    return ToolBox(
        db,
        sample_rows=settings.sample_rows,
        pii_columns=settings.pii_columns,
        max_chars=settings.max_result_chars,
    )
