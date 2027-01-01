import json
from collections.abc import Callable, Iterator
from pathlib import Path

import anthropic
import httpx2
import pytest
from fakes import FakeAnthropic, ScriptedSQLModel, tool_turn

from sqlagent import cli
from sqlagent.agent import SQLAgent
from sqlagent.db import Database
from sqlagent.evals import (
    EvalAborted,
    EvalQuestion,
    EvalSetError,
    compare_results,
    load_questions,
    run_eval,
)
from sqlagent.guard import check_select_only
from sqlagent.llm import ClaudeClient
from sqlagent.tools import ToolBox

QUESTIONS = load_questions()


@pytest.fixture
def score_db(seeded_db: Path) -> Iterator[Database]:
    with Database(seeded_db, max_rows=10_000) as database:
        yield database


def agent_factory(client: object, db: Database) -> Callable[[], SQLAgent]:
    llm = ClaudeClient(client=client)
    return lambda: SQLAgent(llm, ToolBox(db), max_steps=4)


# --- the shipped question set -------------------------------------------------------------


def test_shipped_set_has_twenty_questions_with_unique_ids() -> None:
    assert len(QUESTIONS) == 20
    assert len({q.id for q in QUESTIONS}) == 20
    assert [q.id for q in QUESTIONS if q.ordered] == ["top_return_categories"]


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q.id)
def test_every_reference_query_passes_the_guard_and_returns_rows(
    question: EvalQuestion, score_db: Database
) -> None:
    check_select_only(question.sql)
    result = score_db.run_query(question.sql)
    assert result.rows and not result.truncated


# Top-N questions only have one right answer if there is no tie at the cut-off.
RANKINGS = {
    "busiest_month": ("SELECT COUNT(*) AS n FROM orders GROUP BY substr(order_date, 1, 7)", 1),
    "top_customers_2025": (
        "SELECT SUM(oi.quantity * oi.unit_price) AS n FROM orders o "
        "JOIN order_items oi ON oi.order_id = o.id WHERE o.order_date LIKE '2025%' "
        "AND o.status != 'cancelled' GROUP BY o.customer_id",
        5,
    ),
    "top_country_by_revenue": (
        "SELECT SUM(oi.quantity * oi.unit_price) AS n FROM orders o "
        "JOIN order_items oi ON oi.order_id = o.id JOIN customers c ON c.id = o.customer_id "
        "WHERE o.status != 'cancelled' GROUP BY c.country",
        1,
    ),
    "best_selling_product": (
        "SELECT SUM(oi.quantity) AS n FROM order_items oi JOIN orders o ON o.id = oi.order_id "
        "WHERE o.status != 'cancelled' GROUP BY oi.product_id",
        1,
    ),
    "top_return_categories": (
        "SELECT COUNT(*) AS n FROM returns r JOIN order_items oi ON oi.id = r.order_item_id "
        "JOIN products p ON p.id = oi.product_id GROUP BY p.category_id",
        3,
    ),
    "largest_refund": ("SELECT refund_amount AS n FROM returns", 1),
}


@pytest.mark.parametrize(("question_id", "ranking"), RANKINGS.items())
def test_ranking_questions_have_no_tie_at_the_cut_off(
    question_id: str, ranking: tuple[str, int], score_db: Database
) -> None:
    sql, n = ranking
    values = [row[0] for row in score_db.run_query(f"{sql} ORDER BY n DESC").rows]
    assert len(set(values[:n])) == n, f"{question_id}: tie inside the top {n}"
    assert values[n - 1] != values[n], f"{question_id}: tie at position {n}"


# --- comparing result sets ----------------------------------------------------------------

EXPECTED = [("Books", 3), ("Toys", 5)]


@pytest.mark.parametrize(
    "actual",
    [
        [("Books", 3), ("Toys", 5)],
        [("Toys", 5), ("Books", 3)],  # row order ignored
        [(5, "Toys"), (3, "Books")],  # column order ignored
        [(2, "Toys", 5.0, "x"), (1, "Books", 3.0, "y")],  # extra columns ignored
        [("books", "3"), ("TOYS ", "5.000")],  # case, padding and numeric text
        [("Books", 3.004), ("Toys", 4.996)],  # rounded to 2 decimals
    ],
)
def test_results_that_contain_the_expected_answer_match(actual: list[tuple]) -> None:
    assert compare_results(EXPECTED, actual) == (True, None)


@pytest.mark.parametrize(
    ("actual", "reason"),
    [
        ([("Books", 3)], "expected 2 rows, got 1"),
        ([("Books", 3), ("Toys", 5), ("Kites", 1)], "expected 2 rows, got 3"),
        ([("Books", 3), ("Toys", 6)], "no column matches expected column 2"),
        ([("Books", 3), ("Toys", 5.01)], "no column matches expected column 2"),
        ([("Books", 5), ("Toys", 3)], "not paired up row by row"),
    ],
)
def test_results_that_differ_do_not_match(actual: list[tuple], reason: str) -> None:
    correct, why = compare_results(EXPECTED, actual)
    assert not correct
    assert reason in why


@pytest.mark.parametrize(
    ("expected", "actual", "same"),
    [
        (0.0634, 0.0561, False),  # both 0.06 at two decimals
        (0.004, 0, False),
        (0.0634, 0.063, True),
        (0.004, 0.0040000001, True),
        (0, 5.7e-14, True),  # what is left when equal sums are subtracted
        (0.285, 0.28500000000000003, True),  # 28.5 / 100 and 0.057 * 5
        (151130.285, 151130.28500000003, True),
        (-0.0634, 0.0634, False),
        (0.25, 0.2549, True),
    ],
)
def test_small_and_noisy_numbers(expected: float, actual: float, same: bool) -> None:
    assert compare_results([(expected,)], [(actual,)])[0] is same


def test_duplicate_rows_count() -> None:
    assert not compare_results([(1,), (1,), (2,)], [(1,), (2,), (2,)])[0]


def test_ordered_questions_check_row_order() -> None:
    assert compare_results(EXPECTED, EXPECTED, ordered=True) == (True, None)
    correct, why = compare_results(EXPECTED, list(reversed(EXPECTED)), ordered=True)
    assert not correct and "no column matches" in why
    assert compare_results(EXPECTED, list(reversed(EXPECTED)))[0]


def test_two_columns_with_the_same_values_are_both_tried() -> None:
    # Column 1 of the expected result could be either 1 or 2 of the actual one.
    expected = [(1, 1, "a"), (2, 1, "b")]
    actual = [("a", 1, 1), ("b", 1, 2)]
    assert compare_results(expected, actual) == (True, None)


def test_empty_results_match_each_other() -> None:
    assert compare_results([], []) == (True, None)


# --- running the harness with a scripted model --------------------------------------------


def test_reference_sql_as_the_answer_scores_full_marks(db: Database, score_db: Database) -> None:
    model = ScriptedSQLModel({q.question: q.sql for q in QUESTIONS})
    report = run_eval(QUESTIONS, agent_factory(model, db), score_db)

    assert (report.correct, report.total, report.accuracy) == (20, 20, 1.0)
    assert report.mean_steps == 2
    # The fake reports 100 input and 20 output tokens per call, two calls per question.
    assert (report.input_tokens, report.output_tokens) == (20 * 200, 20 * 40)
    assert report.model == "claude-opus-5-5"
    assert all(r.scored_sql == q.sql for r, q in zip(report.results, QUESTIONS, strict=True))


def test_wrong_and_missing_answers_are_reported_with_reasons(
    db: Database, score_db: Database
) -> None:
    by_id = {q.id: q for q in QUESTIONS}
    chosen = [by_id[i] for i in ("customer_count", "orders_by_status", "revenue_2025")]
    chosen += [by_id["top_return_categories"], by_id["largest_refund"], by_id["busiest_month"]]
    answers = {
        # Right answer, different shape: extra columns, other names and order.
        "How many customers are there?": "SELECT 'all' AS scope, COUNT(id) AS n FROM customers",
        by_id["orders_by_status"].question: "SELECT status, COUNT(*) FROM orders "
        "WHERE status != 'cancelled' GROUP BY status",
        # Counts cancelled orders too.
        by_id["revenue_2025"].question: "SELECT SUM(oi.quantity * oi.unit_price) "
        "FROM orders o JOIN order_items oi ON oi.order_id = o.id "
        "WHERE o.order_date LIKE '2025%'",
        # Right categories, alphabetical instead of most to fewest.
        by_id["top_return_categories"].question: (
            f"SELECT name FROM ({by_id['top_return_categories'].sql}) ORDER BY name"
        ),
        by_id["largest_refund"].question: None,  # answers from memory
        by_id["busiest_month"].question: "DELETE FROM orders",  # blocked, so no SQL ran
    }
    report = run_eval(chosen, agent_factory(ScriptedSQLModel(answers), db), score_db)
    results = {r.id: r for r in report.results}

    assert results["customer_count"].correct
    assert "expected 4 rows, got 3" in results["orders_by_status"].reason
    assert "no column matches" in results["revenue_2025"].reason
    assert not results["top_return_categories"].correct
    assert results["largest_refund"].reason == "the agent answered without running any SQL"
    assert results["largest_refund"].steps == 1
    assert results["busiest_month"].reason == "the agent answered without running any SQL"
    assert (report.correct, report.total) == (1, 6)


def test_runs_that_do_not_finish_are_wrong(db: Database, score_db: Database) -> None:
    question = QUESTIONS[0]

    def one_step_agent() -> SQLAgent:
        # Runs the right query, then hits the step cap before it can answer.
        fake = FakeAnthropic([tool_turn(("run_sql", {"query": question.sql}))])
        return SQLAgent(ClaudeClient(client=fake), ToolBox(db), max_steps=1)

    report = run_eval([question], one_step_agent, score_db)
    assert not report.results[0].correct
    assert report.results[0].reason.startswith("run ended with status max_steps")


def test_api_failure_on_the_first_call_stops_the_eval(db: Database, score_db: Database) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    fake = FakeAnthropic([anthropic.APIConnectionError(request=request)])
    with pytest.raises(EvalAborted, match="Could not reach"):
        run_eval(QUESTIONS, agent_factory(fake, db), score_db)
    assert len(fake.calls) == 1  # the other 19 questions were never sent


def test_ctrl_c_stops_the_eval_and_not_just_one_question(db: Database, score_db: Database) -> None:
    fake = FakeAnthropic([KeyboardInterrupt()])
    with pytest.raises(EvalAborted, match=r"Ctrl\+C, after 0 questions"):
        run_eval(QUESTIONS, agent_factory(fake, db), score_db)


def test_broken_reference_sql_fails_before_any_model_call(db: Database, score_db: Database) -> None:
    broken = EvalQuestion(id="bad", question="?", sql="SELECT nope FROM orders")
    fake = FakeAnthropic([])
    with pytest.raises(EvalSetError, match="Reference SQL for 'bad' failed"):
        run_eval([QUESTIONS[0], broken], agent_factory(fake, db), score_db)
    assert fake.calls == []


# --- loading question sets ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "empty"),
        ("[[question]]\nid = 'a'\nquestion = 'q'\n", "Invalid question"),
        (
            "[[question]]\nid = 'a'\nquestion = 'q'\nsql = 'SELECT 1'\n" * 2,
            "Duplicate question ids: a",
        ),
        ("[[question]\n", "Could not read"),
    ],
)
def test_bad_question_files_are_rejected(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "set.toml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EvalSetError, match=message):
        load_questions(path)


def test_missing_question_file(tmp_path: Path) -> None:
    with pytest.raises(EvalSetError, match="Could not read"):
        load_questions(tmp_path / "nope.toml")


# --- the CLI ------------------------------------------------------------------------------

SMALL_SET = """
[[question]]
id = "customer_count"
question = "How many customers are there?"
sql = "SELECT COUNT(*) FROM customers"

[[question]]
id = "order_count"
question = "How many orders are there?"
sql = "SELECT COUNT(*) FROM orders"
"""


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seeded_db: Path) -> Path:
    monkeypatch.setenv("SQLAGENT_TRACE_FILE", "")
    monkeypatch.setenv("SQLAGENT_DB", str(seeded_db))
    path = tmp_path / "small.toml"
    path.write_text(SMALL_SET, encoding="utf-8")
    return path


def use_scripted_model(monkeypatch: pytest.MonkeyPatch, answers: dict[str, str | None]) -> None:
    model = ScriptedSQLModel(answers)
    monkeypatch.setattr(cli, "ClaudeClient", lambda **_: ClaudeClient(client=model))


def test_eval_command_prints_accuracy_and_writes_a_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, cli_env: Path, tmp_path: Path
) -> None:
    use_scripted_model(
        monkeypatch,
        {
            "How many customers are there?": "SELECT COUNT(*) FROM customers",
            "How many orders are there?": "SELECT COUNT(*) FROM customers",
        },
    )
    out = tmp_path / "reports" / "eval.json"
    code = cli.main(["eval", "--questions", str(cli_env), "--out", str(out)])

    printed = capsys.readouterr().out
    assert code == 0
    assert "accuracy  1/2 (50.0%)" in printed
    assert "steps     2.0 per question on average" in printed
    assert "tokens    400 input / 80 output (0 cached)" in printed
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [r["correct"] for r in report["results"]] == [True, False]
    assert report["results"][1]["reason"].startswith("no column matches")


def test_min_accuracy_sets_the_exit_code(monkeypatch: pytest.MonkeyPatch, cli_env: Path) -> None:
    use_scripted_model(
        monkeypatch,
        {"How many customers are there?": "SELECT 1", "How many orders are there?": "SELECT 1"},
    )
    assert cli.main(["eval", "--questions", str(cli_env), "--min-accuracy", "0.5"]) == 1


def test_min_accuracy_must_be_a_fraction(cli_env: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["eval", "--questions", str(cli_env), "--min-accuracy", "80"])
    assert exc.value.code == 2


def test_only_runs_the_named_questions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, cli_env: Path
) -> None:
    use_scripted_model(monkeypatch, {"How many orders are there?": "SELECT COUNT(*) FROM orders"})
    assert cli.main(["eval", "--questions", str(cli_env), "--only", "order_count"]) == 0
    assert "accuracy  1/1" in capsys.readouterr().out
    assert cli.main(["eval", "--questions", str(cli_env), "--only", "nope"]) == 2


def test_eval_without_credentials_stops_before_any_question(
    capsys: pytest.CaptureFixture, cli_env: Path
) -> None:
    # conftest removes the API key, so the real client refuses to start.
    assert cli.main(["eval", "--questions", str(cli_env)]) == 2
    printed = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in printed
    assert "accuracy" not in printed
