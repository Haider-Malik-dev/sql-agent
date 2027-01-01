import io
import json
import sqlite3
import sys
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


def use_fake_llm(monkeypatch: pytest.MonkeyPatch, responses: list) -> FakeAnthropic:
    fake = FakeAnthropic(responses)
    monkeypatch.setattr(cli, "ClaudeClient", lambda **_: ClaudeClient(client=fake))
    return fake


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


def test_other_databases_are_not_taken_for_the_sample_shop(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The prompt used to say the data was an e-commerce business with ISO dates, whatever
    # --db pointed at.
    fake = use_fake_llm(monkeypatch, [text_turn("Two.")])
    questions = iter(["How many files are there?", ""])
    monkeypatch.setattr(cli.console, "input", lambda *args: next(questions))
    assert cli.main(["--db", str(db_path), "chat"]) == 0
    assert f"Ask about {db_path.name}." in capsys.readouterr().out
    [request] = fake.calls
    for word in ("commerce", "shop", "order", "customer"):
        assert word not in request["system"]


def test_ctrl_c_during_a_question_does_not_end_the_chat(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # It used to close the chat with a traceback, and the earlier questions were gone.
    fake = use_fake_llm(
        monkeypatch,
        [
            text_turn("One."),
            tool_turn(("list_tables", {})),
            KeyboardInterrupt(),
            text_turn("It is /a/b."),
        ],
    )
    questions = iter(["How many files?", "Show every one", "Which is it?", ""])
    monkeypatch.setattr(cli.console, "input", lambda *args: next(questions))

    assert cli.main(["--db", str(db_path), "chat"]) == 0

    assert "Stopped with Ctrl+C" in capsys.readouterr().out
    # The stopped question is out of the history, and the one before it is still there.
    asked = [m["content"] for m in fake.calls[-1]["messages"] if m["role"] == "user"]
    assert asked == ["How many files?", "Which is it?"]


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_redirected_output_is_utf8(
    monkeypatch: pytest.MonkeyPatch, db_path: Path, flags: list[str]
) -> None:
    # On Windows, `sqlagent ask ... --json > run.json` gives Python a cp1252 stdout, which
    # can't encode an arrow. The run used to crash after the model had already answered.
    answer = "Revenue went from 5 → 7 million."
    use_fake_llm(monkeypatch, [text_turn(answer)])
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252"))

    assert cli.main(["--db", str(db_path), "ask", *flags, "How did revenue change?"]) == 0
    sys.stdout.flush()
    printed = written.getvalue().decode("utf-8")
    assert answer in (json.loads(printed)["answer"] if flags else printed)
