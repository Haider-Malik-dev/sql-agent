import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from sqlagent.db import Database, DatabaseError, QueryTimeoutError
from sqlagent.guard import UnsafeQueryError
from sqlagent.tools import TOOL_DEFINITIONS, ToolBox

SLOW_QUERY = (
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n"
)


def make_db(path: Path, script: str) -> Path:
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(script)
    return path


def test_missing_database_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(DatabaseError, match="sqlagent seed"):
        Database(tmp_path / "nope.db")


def test_path_that_is_not_a_database_has_helpful_error(tmp_path: Path) -> None:
    # Both used to escape as sqlite3 errors, the first one only after a model call.
    notes = tmp_path / "notes.txt"
    notes.write_text("just some notes " * 100, encoding="utf-8")
    for path in (notes, tmp_path):
        with pytest.raises(DatabaseError, match="Could not open"):
            Database(path)


def test_connection_is_read_only_even_without_the_guard(db: Database) -> None:
    # Bypass run_query on purpose: the connection itself must refuse writes.
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        db._conn.execute("DELETE FROM orders")


def test_attach_and_vacuum_into_are_off_at_the_connection(db: Database, tmp_path: Path) -> None:
    # Bypass the guard. On a plain mode=ro connection, ATTACH creates the file if it is
    # missing and VACUUM INTO writes a full copy of the database to it.
    target = (tmp_path / "copy.db").as_posix()
    for sql in (f"ATTACH '{target}' AS other", f"VACUUM INTO '{target}'"):
        with pytest.raises(sqlite3.OperationalError, match="too many attached databases"):
            db._conn.execute(sql)
    assert not (tmp_path / "copy.db").exists()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT file FROM pragma_database_list",  # would reveal the database's path
        "SELECT * FROM pragma_table_info('orders')",
        "PRAGMA user_version",
        "PRAGMA data_version = 1",
        "SELECT load_extension('evil.so')",
        "DELETE FROM orders",
        "INSERT INTO categories VALUES (99, 'x')",
        "BEGIN",
        "ATTACH 'other.db' AS other",
    ],
)
def test_authorizer_refuses_non_reads_without_the_guard(db: Database, sql: str) -> None:
    # _execute_untrusted skips the sqlglot guard, so this is SQLite's authorizer on its own.
    with pytest.raises(DatabaseError, match="not authorized|too many attached"):
        db._execute_untrusted(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT o.status, count(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
        "GROUP BY o.status",
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 3) "
        "SELECT x FROM n",
        "SELECT id, rank() OVER (ORDER BY price DESC) FROM products LIMIT 3",
        "SELECT json_extract('{\"a\": 1}', '$.a'), strftime('%Y', '2025-03-01')",
        "SELECT name FROM sqlite_master WHERE type = 'table'",
    ],
)
def test_authorizer_allows_ordinary_reads(db: Database, sql: str) -> None:
    assert db._execute_untrusted(sql).rows


def test_authorizer_is_lifted_after_each_query(db: Database) -> None:
    with pytest.raises(DatabaseError, match="not authorized"):
        db._execute_untrusted("PRAGMA user_version")
    # describe_table reads pragma_table_info itself, which the authorizer would refuse.
    assert db.describe_table("orders").columns


@pytest.fixture
def fts_db(tmp_path: Path) -> Iterator[Database]:
    try:
        path = make_db(
            tmp_path / "fts.db",
            """
            CREATE VIRTUAL TABLE docs USING fts5(title, body);
            INSERT INTO docs VALUES ('Returns', 'refund policy'), ('Shipping', 'two days');
            """,
        )
    except sqlite3.OperationalError as e:
        pytest.skip(f"this SQLite has no FTS5: {e}")
    with Database(path) as database:
        yield database


def test_full_text_tables_can_be_searched(fts_db: Database) -> None:
    # FTS5 reads PRAGMA data_version on every search, so the authorizer used to refuse
    # any query on a full-text table.
    found = fts_db.run_query(
        "SELECT title, snippet(docs, 1, '[', ']', '', 5) FROM docs "
        "WHERE docs MATCH 'refund' ORDER BY rank"
    )
    assert found.rows == [("Returns", "[refund] policy")]
    assert len(fts_db.run_query("SELECT * FROM docs").rows) == 2


ATTACKS = [
    "INSERT INTO docs VALUES ('x', 'y')",
    "INSERT INTO docs(docs) VALUES ('delete-all')",
    "DELETE FROM docs",
    "UPDATE docs SET title = 'x'",
    "DROP TABLE docs",
    "WITH d AS (SELECT 1) DELETE FROM docs",
    "ATTACH 'other.db' AS other",
    "PRAGMA user_version",
    "PRAGMA data_version = 1",
    "SELECT * FROM pragma_table_info('docs')",
    "SELECT load_extension('evil.so') FROM docs",
    "SELECT fts3_tokenizer('simple') FROM docs",
]


@pytest.mark.parametrize("sql", [*ATTACKS, "PRAGMA data_version", "SELECT 1; DELETE FROM docs"])
def test_full_text_tables_open_no_way_past_the_guard(fts_db: Database, sql: str) -> None:
    fts_db.run_query("SELECT * FROM docs")
    with pytest.raises(UnsafeQueryError):
        fts_db.run_query(sql)


@pytest.mark.parametrize("sql", ATTACKS)
def test_full_text_tables_open_no_way_past_the_authorizer(fts_db: Database, sql: str) -> None:
    fts_db.run_query("SELECT * FROM docs")
    with pytest.raises(DatabaseError, match="not authorized|too many attached"):
        fts_db._execute_untrusted(sql)
    assert len(fts_db.run_query("SELECT * FROM docs").rows) == 2


def test_huge_values_are_refused_instead_of_allocated(db: Database) -> None:
    with pytest.raises(DatabaseError, match="too big"):
        db.run_query("SELECT zeroblob(1000000000)")
    assert db.run_query("SELECT length(zeroblob(1000))").rows == [(1000,)]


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


def test_a_query_with_few_slow_rows_is_cancelled_in_time(seeded_db: Path) -> None:
    # The clock used to be read every 10,000 instructions. These 300 rows need fewer than that,
    # so the query ran for 46 seconds under a 5 second timeout.
    slow_rows = (
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 300) "
        "SELECT count(*) FROM n WHERE printf('%.*c', 100000 + x, 'a') "
        "LIKE ('%' || printf('%.*c', 400, 'a') || 'b')"
    )
    with Database(seeded_db, timeout_s=0.3) as db:
        start = time.monotonic()
        with pytest.raises(QueryTimeoutError):
            db.run_query(slow_rows)
        assert time.monotonic() - start < 5
        # The connection is still usable afterwards.
        assert db.run_query("SELECT 1").rows == [(1,)]


def test_a_single_comparison_cannot_outlast_the_timeout(db: Database) -> None:
    # Nothing can stop SQLite inside one LIKE. With a pattern of 10,000 characters and a text of
    # 400,000 it took 15 to 22 seconds, and both could be longer.
    for operator, wildcard in (("LIKE", "%"), ("GLOB", "*")):
        with pytest.raises(DatabaseError, match="pattern too complex"):
            db.run_query(
                f"SELECT printf('%.*c', 400000, 'a') {operator} "
                f"('{wildcard}' || printf('%.*c', 10000, 'a') || 'b')"
            )
    assert db.run_query("SELECT 'refund policy' LIKE '%policy'").rows == [(1,)]


def test_sql_errors_become_database_errors(db: Database) -> None:
    with pytest.raises(DatabaseError, match="no such column"):
        db.run_query("SELECT total FROM orders")


def test_describe_table_includes_foreign_keys_and_samples(db: Database) -> None:
    info = db.describe_table("orders")
    assert [c["name"] for c in info.columns] == ["id", "customer_id", "order_date", "status"]
    assert info.foreign_keys == [{"column": "customer_id", "references": "customers.id"}]
    assert len(info.sample_rows) == 3


def test_foreign_key_without_a_column_names_the_primary_key(tmp_path: Path) -> None:
    # `REFERENCES customers` is valid and common. It used to reach the model as customers.None.
    path = make_db(
        tmp_path / "fk.db",
        """
        CREATE TABLE customers (code TEXT PRIMARY KEY);
        CREATE TABLE rooms (floor INTEGER, number INTEGER, PRIMARY KEY (number, floor));
        CREATE TABLE bookings (
            customer TEXT REFERENCES customers,
            room_number INTEGER,
            room_floor INTEGER,
            agent INTEGER REFERENCES missing_table,
            FOREIGN KEY (room_number, room_floor) REFERENCES rooms
        );
        """,
    )
    with Database(path) as db:
        keys = {k["column"]: k["references"] for k in db.describe_table("bookings").foreign_keys}
    assert keys == {
        "customer": "customers.code",
        "room_number": "rooms.number",
        "room_floor": "rooms.floor",
        "agent": "missing_table",
    }


def test_generated_columns_are_described(tmp_path: Path) -> None:
    # They used to be missing from "columns", so the model was never told that the table
    # already had the total it was asked for.
    path = make_db(
        tmp_path / "items.db",
        """
        CREATE TABLE items (
            qty INTEGER, price REAL,
            total REAL AS (qty * price),
            label TEXT GENERATED ALWAYS AS (qty || ' pcs') STORED
        );
        INSERT INTO items (qty, price) VALUES (2, 3.5);
        """,
    )
    with Database(path) as db:
        info = db.describe_table("items")
    assert [(c["name"], c["type"]) for c in info.columns] == [
        ("qty", "INTEGER"),
        ("price", "REAL"),
        ("total", "REAL"),
        ("label", "TEXT"),
    ]
    assert info.sample_columns == [c["name"] for c in info.columns]


def test_hidden_columns_of_a_full_text_table_are_not_described(fts_db: Database) -> None:
    info = fts_db.describe_table("docs")
    assert [c["name"] for c in info.columns] == info.sample_columns == ["title", "body"]


@pytest.mark.parametrize("name", ["sqlitestats", 'the "old" orders', "ORDERS"])
def test_every_table_is_listed_and_described_whatever_its_name(tmp_path: Path, name: str) -> None:
    # The first was left out of list_tables, the second came back without sample rows and with
    # a wrong reason, and the third was unknown although run_sql could read it.
    quoted = name.replace('"', '""')
    path = make_db(
        tmp_path / "t.db", f'CREATE TABLE "{quoted}" (x); INSERT INTO "{quoted}" VALUES (7);'
    )
    with Database(path) as db:
        assert db.list_tables() == [name]
        info = db.describe_table(name.lower())
    assert (info.name, info.sample_rows) == (name, [(7,)])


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
        # Used to escape the guard as a sqlglot TokenError and crash the agent loop.
        ("run_sql", {"query": "SELECT 'unterminated"}, "Could not parse"),
        ("run_sql", {"query": "SELECT load_extension('evil.so')"}, "not allowed"),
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


def _describe(box: ToolBox, table: str) -> dict:
    outcome = box.run("describe_table", {"table_name": table})
    assert not outcome.is_error
    return json.loads(outcome.content)


def test_describe_table_masks_pii_columns_in_samples(db: Database) -> None:
    described = _describe(ToolBox(db), "customers")
    raw = db.describe_table("customers")
    first_raw = dict(zip(raw.sample_columns, raw.sample_rows[0], strict=True))
    first = described["sample_rows"][0]

    assert described["masked_columns"] == ["email", "phone"]
    assert first["email"] == first_raw["email"][0] + "***@example.com"
    # Only the punctuation and the last two digits of the phone number survive.
    assert first["phone"][-2:] == first_raw["phone"][-2:]
    assert set(first["phone"][:-2]) <= set("+* ")
    # Columns that aren't configured come through unchanged.
    assert first["first_name"] == first_raw["first_name"]
    assert first["id"] == first_raw["id"]


def test_tables_without_pii_have_no_masked_columns_key(db: Database) -> None:
    described = _describe(ToolBox(db), "orders")
    assert "masked_columns" not in described
    assert len(described["sample_rows"]) == 3


def test_text_in_an_old_windows_encoding_is_read(tmp_path: Path) -> None:
    # One such value used to fail every query that returned it.
    path = make_db(
        tmp_path / "shops.db",
        """
        CREATE TABLE shops (id INTEGER PRIMARY KEY, name TEXT, phone TEXT);
        INSERT INTO shops VALUES (1, CAST(x'436166e9' AS TEXT), '555-0100'), (2, 'Łódź', NULL);
        """,
    )
    with Database(path) as db:
        assert db.run_query("SELECT name FROM shops ORDER BY id").rows == [("Café",), ("Łódź",)]
        described = _describe(ToolBox(db, pii_columns=("shops.phone",)), "shops")
    assert described["sample_rows"] == [
        {"id": 1, "name": "Café", "phone": "***-**00"},
        {"id": 2, "name": "Łódź", "phone": None},
    ]


def test_describe_table_still_returns_columns_when_a_sample_cannot_be_read(tmp_path: Path) -> None:
    # A value over the size limit used to crash the whole run.
    path = tmp_path / "photos.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE photos (id INTEGER PRIMARY KEY, data)")
        conn.execute("INSERT INTO photos VALUES (1, zeroblob(2000000))")
        conn.commit()
    with Database(path) as db:
        described = _describe(ToolBox(db), "photos")
    assert [c["name"] for c in described["columns"]] == ["id", "data"]
    assert described["sample_rows"] == []
    assert "could not be read" in described["note"]


def test_a_database_locked_by_another_program_is_a_tool_error(tmp_path: Path) -> None:
    # A write by another program in the middle of a run used to end it with a traceback, and
    # the tokens already spent on the question were lost with it.
    path = make_db(tmp_path / "busy.db", "CREATE TABLE t (x); INSERT INTO t VALUES (1);")
    calls = [
        ("list_tables", {}),
        ("describe_table", {"table_name": "t"}),
        ("run_sql", {"query": "SELECT x FROM t"}),
    ]
    with Database(path) as db, closing(sqlite3.connect(path, isolation_level=None)) as writer:
        db._conn.execute("PRAGMA busy_timeout = 0")
        toolbox = ToolBox(db)
        writer.execute("BEGIN EXCLUSIVE")
        for name, tool_input in calls:
            outcome = toolbox.run(name, tool_input)
            assert outcome.is_error
            assert "database is locked" in outcome.content
        writer.execute("ROLLBACK")
        assert not any(toolbox.run(name, tool_input).is_error for name, tool_input in calls)


def test_sample_rows_can_be_turned_off(db: Database) -> None:
    box = ToolBox(db, sample_rows=0)
    outcome = box.run("describe_table", {"table_name": "customers"})
    described = json.loads(outcome.content)
    assert "sample_rows" not in described and "masked_columns" not in described
    assert outcome.row_count == 0
    assert [c["name"] for c in described["columns"]][:4] == [
        "id",
        "first_name",
        "last_name",
        "email",
    ]


def test_sample_row_count_and_mask_rules_are_configurable(db: Database) -> None:
    box = ToolBox(db, sample_rows=5, pii_columns=("*.last_name",))
    described = _describe(box, "customers")
    assert len(described["sample_rows"]) == 5
    assert described["masked_columns"] == ["last_name"]
    assert "@example.com" in described["sample_rows"][0]["email"]
    assert "***" not in described["sample_rows"][0]["email"]


@pytest.fixture
def articles_db(tmp_path: Path) -> Iterator[Database]:
    path = make_db(
        tmp_path / "articles.db",
        """
        CREATE TABLE articles (id INTEGER PRIMARY KEY, body TEXT, cover BLOB);
        WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 60)
        INSERT INTO articles SELECT i, replace(hex(zeroblob(1500)), '00', 'word '), zeroblob(300)
        FROM n;
        UPDATE articles SET body = replace(hex(zeroblob(90000)), '00', 'long ') WHERE id = 60;
        """,
    )
    with Database(path) as database:
        yield database


def test_long_text_is_cut_to_the_character_limit(articles_db: Database) -> None:
    # Only the number of rows was limited, so 60 articles of 7,500 characters all went to the
    # model at once.
    outcome = ToolBox(articles_db, max_chars=40_000).run(
        "run_sql", {"query": "SELECT id, body FROM articles ORDER BY id"}
    )
    result = json.loads(outcome.content)
    assert [row[0] for row in result["rows"]] == [1, 2, 3, 4, 5]
    assert all(len(row[1]) == 7_500 for row in result["rows"])  # whole rows, not cut ones
    assert "first 5 rows to stay under 40,000 characters" in result["note"]
    assert (outcome.row_count, outcome.truncated) == (5, True)
    assert len(outcome.content) < 41_000


def test_a_single_row_over_the_limit_has_its_long_values_cut(articles_db: Database) -> None:
    outcome = ToolBox(articles_db, max_chars=40_000).run(
        "run_sql", {"query": "SELECT id, body FROM articles ORDER BY id DESC"}
    )
    result = json.loads(outcome.content)
    [[number, body]] = result["rows"]
    assert number == 60
    assert body.startswith("long long ") and body.endswith("... [cut, 450,000 characters in all]")
    assert "first row alone is over" in result["note"]
    assert outcome.truncated and len(outcome.content) < 41_000


def test_samples_show_the_start_of_long_text_and_the_size_of_binary_data(
    articles_db: Database,
) -> None:
    first = _describe(ToolBox(articles_db), "articles")["sample_rows"][0]
    assert first["body"] == "word " * 40 + "... [cut, 7,500 characters in all]"
    assert first["cover"] == "<300 bytes of binary data>"


BLOCKED = ("customers.email", "customers.phone")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT email FROM customers",
        "SELECT * FROM customers",
        'SELECT c."EMAIL" AS x FROM customers AS c',
        "SELECT id FROM customers WHERE email LIKE 'a%'",
        "SELECT id FROM customers ORDER BY phone",
        "SELECT COUNT(DISTINCT substr(email, 1, 1)) FROM customers",
        "WITH c AS (SELECT * FROM customers) SELECT phone FROM c",
        "SELECT (SELECT max(email) FROM customers) FROM orders LIMIT 1",
        "SELECT json_group_array(email) FROM customers",
    ],
)
def test_blocked_columns_cannot_be_read_in_any_way(seeded_db: Path, sql: str) -> None:
    with Database(seeded_db, blocked_columns=BLOCKED) as db:
        outcome = ToolBox(db).run("run_sql", {"query": sql})
    assert outcome.is_error
    assert "holds personal data and can't be used in a query" in outcome.content
    assert "customers.email" in outcome.content or "customers.phone" in outcome.content
    assert "@example.com" not in outcome.content


def test_blocking_leaves_the_rest_of_the_table_usable(seeded_db: Path) -> None:
    with Database(seeded_db, blocked_columns=BLOCKED) as db:
        assert db.run_query("SELECT COUNT(*) FROM customers").rows == [(500,)]
        assert db.run_query(
            "SELECT c.city FROM customers c JOIN orders o ON o.customer_id = c.id LIMIT 1"
        ).rows
        described = _describe(ToolBox(db), "customers")
        assert described["blocked_columns"] == ["email", "phone"]
        assert len(described["sample_rows"]) == 3
        # An ordinary mistake still gets SQLite's own message.
        with pytest.raises(DatabaseError, match="no such column: nope"):
            db.run_query("SELECT nope FROM customers")


def test_a_blocked_column_cannot_be_read_through_a_view(tmp_path: Path) -> None:
    path = make_db(
        tmp_path / "views.db",
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, email TEXT);
        INSERT INTO customers VALUES (1, 'ann@example.com');
        CREATE VIEW contacts AS SELECT id, email AS address FROM customers;
        """,
    )
    with Database(path, blocked_columns=("*.email",)) as db:
        assert db.run_query("SELECT id FROM customers").rows == [(1,)]
        # SQLite resolves every column of a view, so one that includes it can't be used at all.
        for sql in ("SELECT address FROM contacts", "SELECT id FROM contacts"):
            with pytest.raises(DatabaseError, match="customers.email .*view contacts reads"):
                db.run_query(sql)


GENERATED = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    email TEXT,
    email_key TEXT GENERATED ALWAYS AS (lower("email")) STORED,
    label TEXT AS (id || ': ' || email_key),
    next_id INTEGER AS (id + 1)
);
INSERT INTO customers (email) VALUES ('Ann.Lee@example.com');
"""


def test_a_generated_copy_of_a_blocked_column_cannot_be_read(tmp_path: Path) -> None:
    # SQLite reports a read of email_key as just that, so the copies of a blocked address could
    # be queried, and describe_table showed them in full next to the masked original.
    path = make_db(tmp_path / "g.db", GENERATED)
    with Database(path, blocked_columns=("customers.email",)) as db:
        for column in ("email_key", "label"):
            with pytest.raises(DatabaseError, match=f"customers.{column} holds personal data"):
                db.run_query(f"SELECT count(*) FROM customers WHERE {column} LIKE 'a%'")
        assert db.run_query("SELECT next_id FROM customers").rows == [(2,)]
        described = _describe(ToolBox(db), "customers")
    assert described["sample_rows"] == [
        {
            "id": 1,
            "email": "A***@example.com",
            "email_key": "a***@example.com",
            "label": "1***@example.com",
            "next_id": 2,
        }
    ]
    assert described["masked_columns"] == ["email", "email_key", "label"]
    assert described["blocked_columns"] == ["email", "email_key", "label"]


def test_a_generated_column_that_cannot_be_parsed_counts_as_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sqlagent.db.generated_column_sources", lambda sql: {})
    path = make_db(tmp_path / "g.db", GENERATED + "CREATE TABLE sums (a, b AS (a + 1));")
    with Database(path, blocked_columns=("customers.email",)) as db:
        with pytest.raises(DatabaseError, match="personal data"):
            db.run_query("SELECT next_id FROM customers")
        # Nothing in this table is blocked, so there is nothing to copy.
        assert db.run_query("SELECT b FROM sums").rows == []


def test_masking_does_not_apply_to_run_sql(db: Database) -> None:
    # Masking covers describe_table samples. Keeping queries out takes blocked_columns.
    outcome = ToolBox(db).run("run_sql", {"query": "SELECT email FROM customers WHERE id = 1"})
    assert json.loads(outcome.content)["rows"] == [["usman.dubois1@example.com"]]


def test_a_table_named_like_a_refused_function_can_be_queried(tmp_path: Path) -> None:
    path = make_db(
        tmp_path / "wiki.db",
        "CREATE TABLE edit (id INTEGER, note TEXT); INSERT INTO edit VALUES (1, 'typo');",
    )
    with Database(path) as db:
        assert db.run_query("SELECT note FROM edit").rows == [("typo",)]
        with pytest.raises(UnsafeQueryError, match="not allowed"):
            db.run_query("SELECT edit(note) FROM edit")


@pytest.fixture
def views_db(tmp_path: Path) -> Iterator[Database]:
    path = make_db(
        tmp_path / "views.db",
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT);
        INSERT INTO customers VALUES (1, 'Ann', 'ann@example.com');
        CREATE VIEW contacts AS SELECT name, email AS address FROM customers;
        CREATE VIEW broken AS SELECT * FROM gone;
        """,
    )
    with Database(path) as database:
        yield database


def test_views_are_listed_described_and_queried(views_db: Database) -> None:
    box = ToolBox(views_db)
    listed = box.run("list_tables", {})
    assert json.loads(listed.content) == {"tables": ["customers"], "views": ["broken", "contacts"]}
    assert listed.row_count == 3
    assert _describe(box, "contacts") == {
        "view": "contacts",
        "columns": [{"name": "name", "type": "TEXT"}, {"name": "address", "type": "TEXT"}],
    }
    assert views_db.run_query("SELECT name FROM contacts").rows == [("Ann",)]


def test_a_view_does_not_show_a_masked_column_under_another_name(views_db: Database) -> None:
    # customers.email is masked in samples; contacts.address is the same data.
    outcome = ToolBox(views_db, pii_columns=("customers.email",)).run(
        "describe_table", {"table_name": "contacts"}
    )
    assert "ann@example.com" not in outcome.content


def test_a_broken_view_is_a_tool_error(views_db: Database) -> None:
    outcome = ToolBox(views_db).run("describe_table", {"table_name": "broken"})
    assert outcome.is_error
    assert "The view 'broken' can't be used" in outcome.content


def test_a_view_cannot_get_a_write_or_a_pragma_past_the_authorizer(tmp_path: Path) -> None:
    path = make_db(
        tmp_path / "hostile.db",
        """
        CREATE TABLE t (id INTEGER);
        CREATE VIEW leak AS SELECT file FROM pragma_database_list;
        """,
    )
    with Database(path) as db:
        with pytest.raises(DatabaseError, match="not authorized"):
            db.run_query("SELECT * FROM leak")
        with pytest.raises(UnsafeQueryError):
            db.run_query("INSERT INTO leak VALUES ('x')")
