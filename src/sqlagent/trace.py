"""Records of what the agent did on each run, written as one JSON line per run."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from io import FileIO
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

try:
    import fcntl
except ImportError:  # Windows
    import msvcrt

    fcntl = None

LOCK_SECONDS = 5.0
# A Windows lock also keeps readers off the locked bytes, so it goes far past any real log.
_LOCK_AT = 2**40

RunStatus = Literal["answered", "max_steps", "max_tokens", "refusal", "error", "cancelled"]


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


@contextmanager
def _locked(f: FileIO) -> Iterator[None]:
    """Hold the file against other writers: threads of the API, or another sqlagent.

    On Windows an append is two steps, find the end and write there, so without a lock two
    runs that finish together write over each other's lines.
    """
    if fcntl:
        fcntl.flock(f, fcntl.LOCK_EX)  # closing the file releases it
        yield
        return
    deadline = time.monotonic() + LOCK_SECONDS
    while True:
        try:
            f.seek(_LOCK_AT)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.002)
    try:
        yield
    finally:
        f.seek(_LOCK_AT)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def append_jsonl(path: Path, result: RunResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{result.model_dump_json()}\n".encode()
    with path.open("ab", buffering=0) as f, _locked(f):
        f.write(line)
