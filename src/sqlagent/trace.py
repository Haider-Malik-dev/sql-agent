"""Records of what the agent did on each run, written as one JSON line per run."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

RunStatus = Literal["answered", "max_steps", "max_tokens", "refusal", "error"]


class ToolCallTrace(BaseModel):
    tool: str
    input: dict[str, Any]
    duration_ms: float
    row_count: int | None = None
    truncated: bool = False
    error: str | None = None


class StepTrace(BaseModel):
    step: int
    stop_reason: str | None
    model: str
    llm_ms: float
    input_tokens: int
    output_tokens: int
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, usage: Any) -> None:
        # Cache fields come back as None when caching didn't apply.
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cache_read_input_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_creation_input_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0


class RunResult(BaseModel):
    question: str
    answer: str
    status: RunStatus
    sql: list[str] = Field(default_factory=list)
    trace: list[StepTrace] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: float = 0.0
    error: str | None = None


def append_jsonl(path: Path, result: RunResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(result.model_dump_json() + "\n")
