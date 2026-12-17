from pathlib import Path

import pytest
from pydantic import ValidationError

from sqlagent.config import Settings


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_EFFORT", "high")
    monkeypatch.setenv("SQLAGENT_MAX_STEPS", "4")
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "logs/t.jsonl")
    settings = Settings.from_env()
    assert (settings.model, settings.effort, settings.max_steps) == ("claude-sonnet-5-5", "high", 4)
    assert settings.trace_path == Path("logs/t.jsonl")


def test_empty_trace_file_disables_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "")
    assert Settings.from_env().trace_path is None


def test_invalid_effort_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_EFFORT", "extreme")
    with pytest.raises(ValidationError):
        Settings.from_env()
