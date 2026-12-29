import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fakes import FakeAnthropic, text_turn, tool_turn

from sqlagent import cli
from sqlagent.llm import ClaudeClient


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "")
    monkeypatch.setenv("COLUMNS", "300")  # keep rich from wrapping the lines asserted on
    path = tmp_path / "paths.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE files ([full path] TEXT)")
        conn.execute("INSERT INTO files VALUES ('/a/b')")
        conn.commit()
    return path


def use_fake_llm(monkeypatch: pytest.MonkeyPatch, responses: list) -> None:
    fake = FakeAnthropic(responses)
    monkeypatch.setattr(cli, "ClaudeClient", lambda **_: ClaudeClient(client=fake))


def test_ask_prints_square_brackets_as_they_are(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, db_path: Path
) -> None:
    # rich reads [full path] as a style and drops it, and raises on an unmatched [/a].
    use_fake_llm(
        monkeypatch,
        [
            tool_turn(("run_sql", {"query": "SELECT [full path] FROM files"})),
            tool_turn(("run_sql", {"query": "SELECT [/a] FROM files"})),
            text_turn("One [full path] value starts with [/a]."),
        ],
    )
    assert cli.main(["--db", str(db_path), "ask", "Which files are there?"]) == 0
    printed = capsys.readouterr().out
    assert "run_sql SELECT [full path] FROM files" in printed
    assert "no such column: /a" in printed
    assert "One [full path] value starts with [/a]." in printed
