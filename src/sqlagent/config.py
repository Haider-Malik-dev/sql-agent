from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_MODEL = "claude-opus-5-5"

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseModel):
    db_path: Path = Path("data/shop.db")
    model: str = DEFAULT_MODEL
    effort: Effort = "medium"
    max_tokens: int = Field(default=16_000, gt=0)
    max_steps: int = Field(default=12, gt=0)
    max_rows: int = Field(default=200, gt=0)
    query_timeout_s: float = Field(default=5.0, gt=0)
    trace_path: Path | None = Path("traces/runs.jsonl")

    @classmethod
    def from_env(cls) -> Settings:
        env_names = {
            "db_path": "SQLAGENT_DB",
            "model": "LLM_MODEL",
            "effort": "LLM_EFFORT",
            "max_steps": "SQLAGENT_MAX_STEPS",
            "max_rows": "SQLAGENT_MAX_ROWS",
            "query_timeout_s": "SQLAGENT_QUERY_TIMEOUT",
        }
        values: dict[str, object] = {
            field: os.environ[name] for field, name in env_names.items() if os.environ.get(name)
        }
        trace = os.environ.get("SQLAGENT_TRACE_FILE")
        if trace is not None:
            # Set but empty means "don't write traces".
            values["trace_path"] = Path(trace) if trace else None
        return cls.model_validate(values)
