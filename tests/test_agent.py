import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import httpx2
import pytest
from fakes import FakeAnthropic, make_message, text_turn, tool_turn

from sqlagent.agent import SQLAgent
from sqlagent.db import Database
from sqlagent.llm import FALLBACK_BETA, ClaudeClient
from sqlagent.tools import ToolBox
from sqlagent.trace import RunResult, append_jsonl

TOP_CUSTOMERS_SQL = """
SELECT c.first_name || ' ' || c.last_name AS customer,
       ROUND(SUM(oi.quantity * oi.unit_price), 2) AS spent
FROM customers c
JOIN orders o ON o.customer_id = c.id
JOIN order_items oi ON oi.order_id = o.id
WHERE strftime('%Y', o.order_date) = '2025' AND o.status != 'cancelled'
GROUP BY c.id
ORDER BY spent DESC
LIMIT 5
"""

AgentFactory = Callable[..., tuple[SQLAgent, FakeAnthropic]]


@pytest.fixture
def make_agent(db: Database, tmp_path: Path) -> AgentFactory:
    def factory(responses: list, max_steps: int = 8) -> tuple[SQLAgent, FakeAnthropic]:
        fake = FakeAnthropic(responses)
        trace_path = tmp_path / "runs.jsonl"
        agent = SQLAgent(
            ClaudeClient(client=fake), ToolBox(db), max_steps=max_steps, trace_path=trace_path
        )
        return agent, fake

    return factory


def test_explores_recovers_from_bad_sql_and_answers(make_agent: AgentFactory, tmp_path: Path):
    describe_two = tool_turn(
        ("describe_table", {"table_name": "customers"}),
        ("describe_table", {"table_name": "orders"}),
    )
    bad_sql = tool_turn(("run_sql", {"query": "SELECT customer_id, SUM(total) FROM orders"}))
    first = tool_turn(("list_tables", {}))
    agent, fake = make_agent(
        [
            first,
            describe_two,
            bad_sql,
            tool_turn(("run_sql", {"query": TOP_CUSTOMERS_SQL})),
            text_turn("The top spender in 2025 was ..."),
        ]
    )

    result = agent.ask("Which 5 customers spent the most in 2025?")

    assert result.status == "answered"
    assert result.answer == "The top spender in 2025 was ..."
    assert result.sql == [TOP_CUSTOMERS_SQL]
    assert [s.stop_reason for s in result.trace] == ["tool_use"] * 4 + ["end_turn"]
    assert len(fake.calls) == 5

    # Both tool calls from one turn are answered together in a single user message.
    results_msg = fake.calls[2]["messages"][-1]
    assert results_msg["role"] == "user"
    assert [r["tool_use_id"] for r in results_msg["content"]] == [
        b.id for b in describe_two.content
    ]

    # The failing query goes back flagged as an error, tied to its tool_use id.
    error_result = fake.calls[3]["messages"][-1]["content"][0]
    assert error_result["is_error"] is True
    assert error_result["tool_use_id"] == bad_sql.content[0].id
    assert "no such column" in error_result["content"]
    assert "no such column" in result.trace[2].tool_calls[0].error

    fixed = result.trace[3].tool_calls[0]
    assert fixed.error is None and fixed.row_count == 5

    # The assistant turn is sent back as the full content list, not just its text.
    assert fake.calls[1]["messages"][1] == {"role": "assistant", "content": first.content}

    assert result.usage.input_tokens == 500
    assert result.usage.output_tokens == 100

    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["status"] == "answered"
    assert logged["trace"][2]["tool_calls"][0]["error"]


def test_request_uses_fallback_effort_and_strict_tools(make_agent: AgentFactory):
    agent, fake = make_agent([text_turn("There are six tables.")])
    agent.ask("How many tables are there?")

    request = fake.calls[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["max_tokens"] == 16_000
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert request["output_config"] == {"effort": "medium"}
    for unsupported in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert unsupported not in request
    assert all(tool["strict"] is True for tool in request["tools"])
    assert request["messages"] == [{"role": "user", "content": "How many tables are there?"}]


def test_guard_blocks_writes_requested_by_the_model(make_agent: AgentFactory, db: Database):
    agent, fake = make_agent(
        [
            tool_turn(("run_sql", {"query": "DELETE FROM orders"})),
            text_turn("I can't modify data."),
        ]
    )
    result = agent.ask("Delete all orders")

    assert result.status == "answered"
    assert result.sql == []
    blocked = fake.calls[1]["messages"][-1]["content"][0]
    assert blocked["is_error"] is True and "Only SELECT" in blocked["content"]
    assert db.run_query("SELECT count(*) FROM orders").rows == [(3000,)]


def test_stops_at_max_steps(make_agent: AgentFactory):
    agent, fake = make_agent([tool_turn(("list_tables", {})) for _ in range(3)], max_steps=3)
    result = agent.ask("Loop forever")

    assert result.status == "max_steps"
    assert "3 steps" in result.error
    assert len(fake.calls) == 3
    assert agent.history == []  # unfinished exchange is dropped


def test_refusal_is_reported_with_details(make_agent: AgentFactory):
    refusal = make_message(
        [],
        "refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "Not allowed."},
    )
    agent, _ = make_agent([refusal])
    result = agent.ask("Something the model won't do")

    assert result.status == "refusal"
    assert "cyber" in result.error and "Not allowed." in result.error
    assert result.answer == "The model declined to answer."
    assert agent.history == []


def test_pause_turn_is_resent_without_a_new_user_message(make_agent: AgentFactory):
    agent, fake = make_agent([text_turn("Working on it", "pause_turn"), text_turn("Done.")])
    result = agent.ask("Long question")

    assert result.status == "answered"
    assert [m["role"] for m in fake.calls[1]["messages"]] == ["user", "assistant"]


def test_max_tokens_is_not_treated_as_an_answer(make_agent: AgentFactory):
    agent, _ = make_agent([text_turn("The answer is", "max_tokens")])
    result = agent.ask("Question")

    assert result.status == "max_tokens"
    assert result.answer == "The answer is"


def test_api_errors_end_the_run_cleanly(make_agent: AgentFactory, tmp_path: Path):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    agent, _ = make_agent([anthropic.APIConnectionError(request=request)])
    result = agent.ask("Question")

    assert result.status == "error"
    assert "Could not reach" in result.error
    assert agent.history == []
    assert json.loads((tmp_path / "runs.jsonl").read_text())["status"] == "error"


def test_ctrl_c_keeps_the_trace_of_the_steps_already_paid_for(
    make_agent: AgentFactory, tmp_path: Path
):
    agent, _ = make_agent([tool_turn(("list_tables", {})), KeyboardInterrupt()])
    result = agent.ask("Question")

    assert result.status == "cancelled"
    assert result.usage.input_tokens == 100
    assert agent.history == []
    assert json.loads((tmp_path / "runs.jsonl").read_text())["status"] == "cancelled"


def test_chat_history_carries_over_between_questions(make_agent: AgentFactory):
    agent, fake = make_agent([text_turn("There are 500 customers."), text_turn("312 of them.")])
    agent.ask("How many customers are there?")
    agent.ask("How many ordered in 2025?")

    roles = [m["role"] for m in fake.calls[1]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert fake.calls[1]["messages"][0]["content"] == "How many customers are there?"


def test_unwritable_trace_file_does_not_lose_the_answer(
    db: Database, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    fake = FakeAnthropic([text_turn("There are 500 customers.")])
    # A folder can't be opened as a file, whatever the platform.
    agent = SQLAgent(ClaudeClient(client=fake), ToolBox(db), trace_path=tmp_path)

    result = agent.ask("How many customers are there?")

    assert result.answer == "There are 500 customers."
    assert f"Could not write the trace to {tmp_path}" in caplog.text


def test_runs_that_finish_together_keep_their_own_trace_lines(tmp_path: Path) -> None:
    # The API answers in threads. On Windows some lines were lost or written over.
    path = tmp_path / "runs.jsonl"

    def write(worker: int) -> None:
        for n in range(60):
            answer = "x" * (n * 13 % 700)
            append_jsonl(
                path,
                RunResult(question=f"{worker}-{n}", answer=answer, status="answered", model="m"),
            )

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(8)))

    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line)["question"] for line in lines]
    assert sorted(questions) == sorted(f"{w}-{n}" for w in range(8) for n in range(60))
