from pathlib import Path

import pytest
from pydantic import ValidationError

from sqlagent.config import Settings


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_EFFORT", "high")
    monkeypatch.setenv("SQLAGENT_MAX_STEPS", "4")
    monkeypatch.setenv("SQLAGENT_MAX_RESULT_CHARS", "5000")
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "logs/t.jsonl")
    settings = Settings.from_env()
    assert (settings.model, settings.effort, settings.max_steps) == ("claude-sonnet-5-5", "high", 4)
    assert settings.max_result_chars == 5000
    assert settings.trace_path == Path("logs/t.jsonl")


def test_empty_trace_file_disables_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "")
    assert Settings.from_env().trace_path is None


def test_invalid_effort_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_EFFORT", "extreme")
    with pytest.raises(ValidationError):
        Settings.from_env()


def test_sample_rows_and_pii_columns_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQLAGENT_SAMPLE_ROWS", "0")
    monkeypatch.setenv("SQLAGENT_PII_COLUMNS", " customers.email , *.Phone,")
    settings = Settings.from_env()
    assert settings.sample_rows == 0
    assert settings.pii_columns == ("customers.email", "*.phone")


def test_pii_defaults_and_empty_value(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings.from_env().pii_columns == ("customers.email", "customers.phone")
    monkeypatch.setenv("SQLAGENT_PII_COLUMNS", "")
    assert Settings.from_env().pii_columns == ()


@pytest.mark.parametrize(
    ("name", "value"), [("SQLAGENT_PII_COLUMNS", "email"), ("SQLAGENT_SAMPLE_ROWS", "500")]
)
def test_invalid_sample_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings.from_env()
