import json
import sqlite3
import time
from pathlib import Path

import pytest

from sqlagent.db import Database, DatabaseError, QueryTimeoutError
from sqlagent.guard import UnsafeQueryError
from sqlagent.tools import TOOL_DEFINITIONS, ToolBox

SLOW_QUERY = (
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n"
)


def test_missing_database_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(DatabaseError, match="sqlagent seed"):
        Database(tmp_path / "nope.db")


def test_connection_is_read_only_even_without_the_guard(db: Database) -> None:
    # Bypass run_query on purpose: the connection itself must refuse writes.
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        db._conn.execute("DELETE FROM orders")


def test_run_query_rejects_writes(db: Database) -> None:
    with pytest.raises(UnsafeQueryError):
        db.run_query("DELETE FROM orders")
    assert db.run_query("SELECT count(*) FROM orders").rows[0][0] == 3000


def test_row_cap_truncates_and_flags(db: Database) -> None:
    result = db.run_query("SELECT * FROM order_items")
    assert len(result.rows) == 50
    assert result.truncated
    assert result.columns == ["id", "order_id", "product_id", "quantity", "unit_price"]


def test_exactly_max_rows_is_not_truncated(db: Database) -> None:
    result = db.run_query("SELECT id FROM customers LIMIT 50")
    assert len(result.rows) == 50
    assert not result.truncated


def test_runaway_query_is_cancelled(seeded_db: Path) -> None:
    with Database(seeded_db, timeout_s=0.2) as db:
        start = time.monotonic()
        with pytest.raises(QueryTimeoutError, match="cancelled"):
            db.run_query(SLOW_QUERY)
        assert time.monotonic() - start < 3
        # The progress handler is cleared afterwards, so normal queries still work.
        assert db.run_query("SELECT 1").rows == [(1,)]


def test_sql_errors_become_database_errors(db: Database) -> None:
    with pytest.raises(DatabaseError, match="no such column"):
        db.run_query("SELECT total FROM orders")


def test_describe_table_includes_foreign_keys_and_samples(db: Database) -> None:
    info = db.describe_table("orders")
    assert [c["name"] for c in info.columns] == ["id", "customer_id", "order_date", "status"]
    assert info.foreign_keys == [{"column": "customer_id", "references": "customers.id"}]
    assert len(info.sample_rows) == 3


def test_describe_table_rejects_unknown_names(db: Database) -> None:
    with pytest.raises(DatabaseError, match="Unknown table"):
        db.describe_table('orders"; DROP TABLE orders; --')


def test_tool_definitions_are_strict() -> None:
    assert [t["name"] for t in TOOL_DEFINITIONS] == ["list_tables", "describe_table", "run_sql"]
    for tool in TOOL_DEFINITIONS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])


def test_toolbox_list_and_describe(db: Database) -> None:
    box = ToolBox(db)
    tables = json.loads(box.run("list_tables", {}).content)["tables"]
    assert tables == ["categories", "customers", "order_items", "orders", "products", "returns"]

    described = json.loads(box.run("describe_table", {"table_name": "returns"}).content)
    assert described["foreign_keys"][0]["references"] == "order_items.id"
    assert set(described["sample_rows"][0]) == {
        "id", "order_item_id", "return_date", "reason", "refund_amount",
    }  # fmt: skip


def test_toolbox_run_sql_reports_truncation(db: Database) -> None:
    outcome = ToolBox(db).run("run_sql", {"query": "SELECT id FROM customers"})
    payload = json.loads(outcome.content)
    assert not outcome.is_error
    assert outcome.truncated and outcome.row_count == 50
    assert "truncated" in payload["note"]
    assert outcome.sql == "SELECT id FROM customers"


@pytest.mark.parametrize(
    ("name", "tool_input", "message"),
    [
        ("run_sql", {"query": "DROP TABLE orders"}, "Only SELECT"),
        ("run_sql", {"query": "SELECT nope FROM orders"}, "no such column"),
        ("run_sql", {"sql": "SELECT 1"}, "Invalid input"),
        ("describe_table", {"table_name": "users"}, "Unknown table"),
        ("drop_everything", {}, "Unknown tool"),
    ],
)
def test_toolbox_errors_are_returned_not_raised(
    db: Database, name: str, tool_input: dict, message: str
) -> None:
    outcome = ToolBox(db).run(name, tool_input)
    assert outcome.is_error
    assert message in outcome.content
    assert outcome.sql is None
