import pytest

from sqlagent.guard import UnsafeQueryError, check_select_only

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
