from collections.abc import Iterator
from pathlib import Path

import anthropic
import httpx2
import pytest
from fakes import FakeAnthropic, text_turn, tool_turn
from fastapi.testclient import TestClient

from sqlagent.api import app, get_llm, get_settings
from sqlagent.config import Settings
from sqlagent.llm import ClaudeClient


@pytest.fixture
def client(seeded_db: Path) -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=seeded_db, trace_path=None)
    use_fake_llm([])  # tests that need model turns replace this
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_fake_llm(responses: list) -> FakeAnthropic:
    fake = FakeAnthropic(responses)
    app.dependency_overrides[get_llm] = lambda: ClaudeClient(client=fake)
    return fake


def test_health_reports_tables(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["tables"] == 6


def test_health_without_database_is_503(client: TestClient, tmp_path: Path) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=tmp_path / "missing.db")
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"


def test_health_with_a_file_that_is_not_a_database_is_503(
    client: TestClient, tmp_path: Path
) -> None:
    path = tmp_path / "shop.db"
    path.write_text("not a database, " * 100, encoding="utf-8")
    app.dependency_overrides[get_settings] = lambda: Settings(db_path=path)
    assert client.get("/health").status_code == 503


def test_ask_returns_answer_sql_and_trace(client: TestClient) -> None:
    use_fake_llm(
        [
            tool_turn(("run_sql", {"query": "SELECT count(*) FROM customers"})),
            text_turn("There are 500 customers."),
        ]
    )
    response = client.post("/ask", json={"question": "How many customers are there?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "There are 500 customers."
    assert body["sql"] == ["SELECT count(*) FROM customers"]
    assert body["trace"][0]["tool_calls"][0]["row_count"] == 1
    assert body["usage"]["input_tokens"] == 200


def test_ask_validates_input(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_ask_maps_llm_failures_to_502(client: TestClient) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    use_fake_llm([anthropic.APIConnectionError(request=request)])
    response = client.post("/ask", json={"question": "Anything"})
    assert response.status_code == 502
    assert "Could not reach" in response.json()["detail"]


def test_describe_table_samples_reach_the_model_masked(client: TestClient) -> None:
    fake = use_fake_llm(
        [
            tool_turn(("describe_table", {"table_name": "customers"})),
            text_turn("Customers have names, emails and phone numbers."),
        ]
    )
    response = client.post("/ask", json={"question": "What is stored about customers?"})

    assert response.status_code == 200
    tool_result = fake.calls[1]["messages"][-1]["content"][0]["content"]
    assert "***@example.com" in tool_result
    assert "usman.dubois1@example.com" not in tool_result
