"""Run the agent over a question set and score it on result sets, not on its prose."""

from __future__ import annotations

import re
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from sqlagent.agent import SQLAgent
from sqlagent.db import Database, DatabaseError
from sqlagent.guard import UnsafeQueryError
from sqlagent.trace import RunResult, RunStatus

DEFAULT_QUESTIONS = "shop_questions.toml"
# Numbers are compared after rounding, so 151130.83 matches 151130.8300000001.
DECIMALS = 2
# Below this, two decimals say too little: a rate of 0.063 would match 0.056, and 0.004 would
# match 0. Such numbers are rounded to two significant digits instead.
SMALL = 0.1
# Upper bound on column mappings tried per question; real results need one or two.
_MAX_MAPPINGS = 10_000
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


class EvalSetError(ValueError):
    """The question set itself is broken: bad file, duplicate id, failing reference SQL."""


class EvalAborted(RuntimeError):
    """A run failed before the model answered at all, so the rest would fail the same way."""


class EvalQuestion(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    sql: str = Field(min_length=1)
    # Only set this when the question asks for an order ("from most to fewest").
    ordered: bool = False


class QuestionResult(BaseModel):
    id: str
    question: str
    correct: bool
    reason: str | None = None
    status: RunStatus
    steps: int
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    duration_ms: float
    scored_sql: str | None = None


class EvalReport(BaseModel):
    model: str
    total: int
    correct: int
    accuracy: float
    mean_steps: float
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    results: list[QuestionResult]


def load_questions(path: Path | None = None) -> list[EvalQuestion]:
    """Read a TOML question set; with no path, the one shipped for the sample database."""
    try:
        if path is None:
            text = resources.files("sqlagent").joinpath(DEFAULT_QUESTIONS).read_text("utf-8")
        else:
            text = path.read_text(encoding="utf-8")
        raw = tomllib.loads(text).get("question", [])
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise EvalSetError(f"Could not read question set: {e}") from e

    try:
        questions = [EvalQuestion.model_validate(q) for q in raw]
    except ValueError as e:
        raise EvalSetError(f"Invalid question in set: {e}") from e
    if not questions:
        raise EvalSetError("Question set is empty: expected [[question]] tables.")
    duplicates = [i for i, n in Counter(q.id for q in questions).items() if n > 1]
    if duplicates:
        raise EvalSetError(f"Duplicate question ids: {', '.join(duplicates)}")
    return questions


def _round(value: float) -> float:
    # The same figure worked out in another order can differ in its last bits. Without this
    # step 0.285 and 0.28500000000000003 round to 0.28 and 0.29.
    value = round(value, 9 if abs(value) < 1 else 6)
    if 0 < abs(value) < SMALL:
        return float(f"{value:.2g}")
    return round(value, DECIMALS)


def _normalise(value: Any) -> Any:
    """Make equal answers compare equal: 2024 == '2024', 6.300000001 == 6.3, 'Books' == 'books'."""
    if isinstance(value, str):
        text = value.strip()
        if _NUMBER.fullmatch(text):
            value = float(text)
        else:
            return text.casefold()
    if isinstance(value, (bool, int, float)):
        return _round(float(value))
    return value


def _sort_key(value: Any) -> tuple[int, Any]:
    # Results can mix None, numbers and text in one column; sort them in groups.
    if value is None:
        return (0, 0)
    if isinstance(value, float):
        return (1, value)
    return (2, str(value))


def _same_values(expected: Sequence[Any], actual: Sequence[Any], ordered: bool) -> bool:
    if ordered:
        return list(expected) == list(actual)
    return Counter(expected) == Counter(actual)


def _mappings(
    candidates: list[list[int]], used: frozenset[int] = frozenset()
) -> Iterator[list[int]]:
    """Every way to give each expected column its own actual column from its candidates."""
    if not candidates:
        yield []
        return
    for k in candidates[0]:
        if k not in used:
            for rest in _mappings(candidates[1:], used | {k}):
                yield [k, *rest]


def compare_results(
    expected: Sequence[Sequence[Any]], actual: Sequence[Sequence[Any]], *, ordered: bool = False
) -> tuple[bool, str | None]:
    """Does `actual` contain the expected result? Returns (match, reason if not).

    Each expected column must match a different column of `actual`, row for row; extra
    columns in `actual` are ignored, and so are column names and order. Rows are compared
    as a multiset unless `ordered` is set.
    """
    if len(actual) != len(expected):
        return False, f"expected {len(expected)} rows, got {len(actual)}"
    if not expected:
        return True, None

    exp_rows = [tuple(_normalise(v) for v in row) for row in expected]
    act_rows = [tuple(_normalise(v) for v in row) for row in actual]
    exp_cols, act_cols = list(zip(*exp_rows, strict=True)), list(zip(*act_rows, strict=True))

    candidates = []
    for i, column in enumerate(exp_cols):
        matches = [k for k, other in enumerate(act_cols) if _same_values(column, other, ordered)]
        if not matches:
            sample = sorted(column, key=_sort_key)[:3]
            return False, (
                f"no column matches expected column {i + 1}: expected values like {sample}, "
                f"got first row {act_rows[0]}"
            )
        candidates.append(matches)

    for tried, mapping in enumerate(_mappings(candidates)):
        if tried >= _MAX_MAPPINGS:
            break
        projected = [tuple(row[k] for k in mapping) for row in act_rows]
        if _same_values(exp_rows, projected, ordered):
            return True, None
    if ordered:
        return False, "the right rows and columns, but not in the right order or pairing"
    return False, "every column has the right values, but they are not paired up row by row"


def _expected_results(questions: list[EvalQuestion], db: Database) -> dict[str, list[tuple]]:
    """Run every reference query first, so a broken set fails before any tokens are spent."""
    expected = {}
    for q in questions:
        try:
            result = db.run_query(q.sql)
        except (DatabaseError, UnsafeQueryError) as e:
            raise EvalSetError(f"Reference SQL for {q.id!r} failed: {e}") from e
        if result.truncated:
            raise EvalSetError(f"Reference SQL for {q.id!r} returns more than {db.max_rows} rows")
        expected[q.id] = result.rows
    return expected


def _score(
    run: RunResult, expected: list[tuple], db: Database, ordered: bool
) -> tuple[bool, str | None, str | None]:
    if run.status != "answered":
        detail = f": {run.error}" if run.error else ""
        return False, f"run ended with status {run.status}{detail}", None
    if not run.sql:
        return False, "the agent answered without running any SQL", None
    # The last successful query is the one the answer should rest on.
    scored = run.sql[-1]
    try:
        actual = db.run_query(scored)
    except (DatabaseError, UnsafeQueryError) as e:
        return False, f"re-running the agent's last query failed: {e}", scored
    if actual.truncated:
        return False, f"the agent's last query returns more than {db.max_rows} rows", scored
    correct, reason = compare_results(expected, actual.rows, ordered=ordered)
    return correct, reason, scored


def run_eval(
    questions: list[EvalQuestion],
    make_agent: Callable[[], SQLAgent],
    db: Database,
    on_result: Callable[[QuestionResult], None] | None = None,
) -> EvalReport:
    """Ask each question with a fresh agent and score its last query against the reference.

    `db` is used for the reference queries and for re-running the agent's query; give it
    a higher row cap than the agent's own connection so long results compare in full.
    """
    expected = _expected_results(questions, db)
    results: list[QuestionResult] = []
    model = ""
    for q in questions:
        # A fresh agent per question: no chat history carries over between questions.
        run = make_agent().ask(q.question)
        if run.status == "error" and not run.trace:
            # Nothing came back from the model at all (bad key, no network). Every other
            # question would fail the same way, so stop instead of paying for retries.
            raise EvalAborted(f"Stopped at {q.id!r}: {run.error}")
        if run.status == "cancelled":
            raise EvalAborted(f"Stopped at {q.id!r} with Ctrl+C, after {len(results)} questions.")
        model = run.model
        correct, reason, scored = _score(run, expected[q.id], db, q.ordered)
        result = QuestionResult(
            id=q.id,
            question=q.question,
            correct=correct,
            reason=reason,
            status=run.status,
            steps=len(run.trace),
            input_tokens=run.usage.input_tokens,
            output_tokens=run.usage.output_tokens,
            cache_read_input_tokens=run.usage.cache_read_input_tokens,
            duration_ms=run.duration_ms,
            scored_sql=scored,
        )
        results.append(result)
        if on_result is not None:
            on_result(result)

    correct_count = sum(r.correct for r in results)
    return EvalReport(
        model=model,
        total=len(results),
        correct=correct_count,
        accuracy=correct_count / len(results) if results else 0.0,
        mean_steps=sum(r.steps for r in results) / len(results) if results else 0.0,
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        cache_read_input_tokens=sum(r.cache_read_input_tokens for r in results),
        results=results,
    )
