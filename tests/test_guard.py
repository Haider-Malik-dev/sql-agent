import pytest

from sqlagent.guard import (
    MAX_QUERY_CHARS,
    UnsafeQueryError,
    check_select_only,
    generated_column_sources,
)

ALLOWED = [
    "SELECT 1",
    "select count(*) from orders;",
    "SELECT c.first_name, SUM(oi.quantity * oi.unit_price) AS spent "
    "FROM customers c JOIN orders o ON o.customer_id = c.id "
    "JOIN order_items oi ON oi.order_id = o.id GROUP BY c.id ORDER BY spent DESC LIMIT 5",
    "WITH yearly AS (SELECT strftime('%Y', order_date) AS y, COUNT(*) AS n FROM orders GROUP BY y) "
    "SELECT * FROM yearly",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT x FROM n",
    "SELECT id FROM customers UNION SELECT customer_id FROM orders",
    "SELECT * FROM orders WHERE status IN (SELECT DISTINCT status FROM orders) -- trailing comment",
    "SELECT count(*) FROM orders; -- a comment after the semicolon is not a second statement",
    "SELECT ';' AS semicolon_in_a_string",
    'SELECT 1 AS "x; DROP TABLE orders"',
    'SELECT "delete" FROM (SELECT 1 AS "delete")',
    "SELECT name FROM sqlite_master WHERE type = 'table'",
    "SELECT replace(email, '@example.com', '') FROM customers",
    # A table can share its name with a function that is refused.
    "SELECT * FROM edit",
    'SELECT e.id FROM "edit" AS e JOIN orders ON orders.id = e.id',
]

BLOCKED = [
    "INSERT INTO categories (name) VALUES ('x')",
    "UPDATE products SET price = 0",
    "DELETE FROM orders",
    "DROP TABLE customers",
    "CREATE TABLE t (id INTEGER)",
    "ALTER TABLE orders ADD COLUMN note TEXT",
    "ATTACH DATABASE 'other.db' AS other",
    "DETACH DATABASE other",
    "PRAGMA writable_schema = 1",
    "PRAGMA table_info(orders)",
    "VACUUM",
    "SELECT 1; DROP TABLE customers",
    "SELECT 1; SELECT 2",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "REPLACE INTO categories VALUES (1, 'x')",
    "",
    "   ",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allows_read_only_selects(sql: str) -> None:
    check_select_only(sql)


@pytest.mark.parametrize("sql", BLOCKED)
def test_blocks_everything_else(sql: str) -> None:
    with pytest.raises(UnsafeQueryError):
        check_select_only(sql)


def test_error_message_names_the_problem() -> None:
    with pytest.raises(UnsafeQueryError, match="exactly one statement"):
        check_select_only("SELECT 1; SELECT 2")
    with pytest.raises(UnsafeQueryError, match="Only SELECT"):
        check_select_only("DELETE FROM orders")


# Inputs built to slip past a statement guard. Each is paired with the reason it is refused.
TRICKY = [
    # Writes hidden in CTEs (SQLite has no DML in CTEs, but sqlglot parses them).
    ("WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x", "DELETE"),
    ("WITH x AS (UPDATE products SET price = 0 RETURNING id) SELECT * FROM x", "UPDATE"),
    (
        "WITH a AS (SELECT 1), b AS (INSERT INTO categories VALUES (9, 'x')) SELECT * FROM a",
        "INSERT",
    ),
    ("WITH x AS (SELECT 1) INSERT INTO categories SELECT 9, 'x' FROM x", "Only SELECT"),
    # Extension loading and file access, at the top level and nested.
    ("SELECT load_extension('evil.so')", "load_extension"),
    ("SELECT LOAD_EXTENSION('evil.so', 'entry')", "LOAD_EXTENSION"),
    ("SELECT * FROM orders WHERE id = load_extension('evil.so')", "load_extension"),
    ("WITH e AS (SELECT load_extension('evil.so')) SELECT * FROM e", "load_extension"),
    ("SELECT 1 UNION ALL SELECT load_extension('evil.so')", "load_extension"),
    ("SELECT readfile('/etc/passwd')", "readfile"),
    ("SELECT writefile('/tmp/x', 'data')", "writefile"),
    ("SELECT fts3_tokenizer('simple')", "fts3_tokenizer"),
    ("SELECT edit('text') FROM edit", "edit"),
    ("SELECT * FROM edit('text')", "edit"),
    ("SELECT * FROM orders JOIN load_extension('evil.so')", "load_extension"),
    ("SELECT * FROM main.load_extension('evil.so')", "load_extension"),
    # ATTACH and friends, alone and inside expressions.
    ("ATTACH 'file:other.db?mode=ro' AS other", "Only SELECT"),
    ("SELECT (ATTACH 'other.db' AS other)", "parse"),
    ("SELECT * FROM orders WHERE id IN (ATTACH DATABASE 'other.db' AS other)", "parse"),
    ("SELECT 1 WHERE (ATTACH 'other.db' AS other) IS NULL", "parse"),
    ("VACUUM INTO '/tmp/copy.db'", "Only SELECT"),
    # Comments hiding a second statement.
    ("SELECT 1 -- note\n; DROP TABLE orders", "exactly one statement"),
    ("SELECT 1 /* ; */ ; DELETE FROM orders", "exactly one statement"),
    ("SELECT 1 /* /* */ ; DELETE FROM orders; /* */", "exactly one statement"),
    ("SELECT ';' ; DROP TABLE orders", "exactly one statement"),
    ("/* SELECT */ DELETE FROM orders", "Only SELECT"),
    # A comment that turns a statement keyword into an alias as far as sqlglot can tell.
    ("SELECT 1 --\nDELETE FROM orders", "DELETE"),
    # PRAGMA in subqueries, as table-valued functions and as bare words.
    ("SELECT * FROM pragma_table_info('orders')", "PRAGMA"),
    ("SELECT file FROM pragma_database_list", "PRAGMA"),
    ('SELECT file FROM "pragma_database_list"', "PRAGMA"),
    ("SELECT * FROM main.pragma_database_list", "PRAGMA"),
    ("SELECT * FROM (SELECT * FROM pragma_function_list)", "PRAGMA"),
    ("WITH p AS (SELECT * FROM pragma_database_list) SELECT * FROM p", "PRAGMA"),
    ("SELECT * FROM orders WHERE id IN (SELECT cid FROM pragma_table_info('orders'))", "PRAGMA"),
    ("SELECT * FROM (PRAGMA table_info(orders))", "PRAGMA"),
    ("SELECT (PRAGMA user_version)", "PRAGMA"),
    # Text the tokenizer can't finish: used to escape the guard as a TokenError.
    ("SELECT 'unterminated", "parse"),
    ('SELECT "unterminated', "parse"),
    # Statements that read but are still out of scope.
    ("EXPLAIN SELECT 1", "Only SELECT"),
    ("BEGIN", "Only SELECT"),
    ("SAVEPOINT s", "Only SELECT"),
]


@pytest.mark.parametrize(("sql", "reason"), TRICKY)
def test_blocks_tricky_inputs(sql: str, reason: str) -> None:
    with pytest.raises(UnsafeQueryError, match=f"(?i){reason}"):
        check_select_only(sql)


def test_rejects_queries_over_the_length_limit_before_parsing() -> None:
    long_in = "SELECT * FROM orders WHERE id IN (" + ",".join(map(str, range(50_000))) + ")"
    assert len(long_in) > MAX_QUERY_CHARS
    with pytest.raises(UnsafeQueryError, match="limit is 20,000"):
        check_select_only(long_in)


def test_a_long_but_legal_query_is_allowed() -> None:
    sql = "SELECT * FROM orders WHERE " + " OR ".join(f"id = {i}" for i in range(1_000))
    assert len(sql) < MAX_QUERY_CHARS
    check_select_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT " + "(" * 3_000 + "1" + ")" * 3_000,
        "SELECT " + "(SELECT " * 500 + "1" + ")" * 500,
    ],
)
def test_deep_nesting_is_an_error_not_a_crash(sql: str) -> None:
    with pytest.raises(UnsafeQueryError, match="parse"):
        check_select_only(sql)


def test_generated_column_sources_reads_every_way_to_write_one() -> None:
    table = """CREATE TABLE t (
        a TEXT CHECK (a <> 'b'),
        [b c] TEXT NOT NULL GENERATED ALWAYS AS (substr([a], 1, 3)) STORED,
        `d` AS (json_extract(a, '$.x') || E) VIRTUAL,
        e INTEGER
    ) STRICT"""
    assert generated_column_sources(table) == {"b c": {"a"}, "d": {"a", "e"}}
    assert generated_column_sources("not a table (") == {}
