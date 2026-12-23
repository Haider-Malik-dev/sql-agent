import sqlite3
from contextlib import closing
from pathlib import Path

from sqlagent.seed import build_rows


def _scalar(db: Path, sql: str) -> object:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchone()[0]


def test_same_seed_gives_identical_data() -> None:
    assert build_rows(seed=7) == build_rows(seed=7)
    assert build_rows(seed=7) != build_rows(seed=8)


def test_row_counts(seeded_db: Path) -> None:
    assert _scalar(seeded_db, "SELECT count(*) FROM customers") == 500
    assert _scalar(seeded_db, "SELECT count(*) FROM categories") == 8
    assert _scalar(seeded_db, "SELECT count(*) FROM orders") == 3000
    assert 100 < _scalar(seeded_db, "SELECT count(*) FROM products") < 150
    assert 5000 < _scalar(seeded_db, "SELECT count(*) FROM order_items") < 8000
    assert 50 < _scalar(seeded_db, "SELECT count(*) FROM returns") < 600


def test_dates_span_2024_to_2026(seeded_db: Path) -> None:
    with closing(sqlite3.connect(seeded_db)) as conn:
        rows = conn.execute("SELECT DISTINCT substr(order_date, 1, 4) FROM orders ORDER BY 1")
        assert [r[0] for r in rows] == ["2024", "2025", "2026"]


def test_foreign_keys_are_consistent(seeded_db: Path) -> None:
    with closing(sqlite3.connect(seeded_db)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    # Only delivered orders can have returns.
    returns_on_undelivered = _scalar(
        seeded_db,
        "SELECT count(*) FROM returns r JOIN order_items oi ON oi.id = r.order_item_id "
        "JOIN orders o ON o.id = oi.order_id WHERE o.status != 'delivered'",
    )
    assert returns_on_undelivered == 0


def test_customers_have_made_up_phone_numbers(seeded_db: Path) -> None:
    with closing(sqlite3.connect(seeded_db)) as conn:
        phones = [r[0] for r in conn.execute("SELECT phone FROM customers")]
    assert len(phones) == 500
    assert all(p.startswith("+") and " 555 " in p for p in phones)
