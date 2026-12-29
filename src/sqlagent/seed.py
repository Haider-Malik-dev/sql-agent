"""Build a small, deterministic e-commerce database for demos and tests."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    id          INTEGER PRIMARY KEY,
    first_name  TEXT NOT NULL,
    last_name   TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    phone       TEXT NOT NULL,
    country     TEXT NOT NULL,
    city        TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE categories (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE products (
    id          INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    name        TEXT NOT NULL,
    price       REAL NOT NULL,
    is_active   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date  TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('delivered', 'shipped', 'processing', 'cancelled'))
);

CREATE TABLE order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL,
    unit_price REAL NOT NULL
);

CREATE TABLE returns (
    id            INTEGER PRIMARY KEY,
    order_item_id INTEGER NOT NULL REFERENCES order_items(id),
    return_date   TEXT NOT NULL,
    reason        TEXT NOT NULL,
    refund_amount REAL NOT NULL
);

CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
"""

FIRST_NAMES = [
    "Aisha", "Ben", "Carlos", "Dana", "Elif", "Farah", "George", "Hana", "Imran", "Julia",
    "Kenji", "Lena", "Mateo", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sami", "Tara",
    "Usman", "Vera", "Will", "Ximena", "Yusuf", "Zoe", "Ali", "Maya", "Noah", "Sara",
]  # fmt: skip
LAST_NAMES = [
    "Ahmed", "Becker", "Costa", "Dubois", "Evans", "Fischer", "Garcia", "Hassan", "Ito",
    "Jensen", "Khan", "Lopez", "Malik", "Novak", "Okafor", "Patel", "Rossi", "Silva",
    "Tanaka", "Ueda", "Weber", "Yilmaz", "Zhang", "Murphy", "Nguyen",
]  # fmt: skip
CITIES = {
    "United States": ["New York", "Austin", "Seattle", "Chicago"],
    "United Kingdom": ["London", "Manchester", "Leeds"],
    "Germany": ["Berlin", "Munich", "Hamburg"],
    "Pakistan": ["Lahore", "Karachi", "Islamabad"],
    "Canada": ["Toronto", "Vancouver"],
    "Spain": ["Madrid", "Barcelona"],
    "Japan": ["Tokyo", "Osaka"],
}
# Weights skew the customer base towards a few markets, like real shops.
COUNTRY_WEIGHTS = [30, 18, 14, 12, 10, 8, 8]
DIALING_CODES = {
    "United States": "1",
    "United Kingdom": "44",
    "Germany": "49",
    "Pakistan": "92",
    "Canada": "1",
    "Spain": "34",
    "Japan": "81",
}

CATALOG: dict[str, tuple[list[str], tuple[float, float]]] = {
    "Electronics": (["Wireless Earbuds", "USB-C Hub", "Bluetooth Speaker", "Webcam", "Power Bank", "Smart Plug"], (19, 180)),
    "Books": (["Cookbook", "Sci-Fi Novel", "Travel Guide", "Biography", "Poetry Collection"], (8, 45)),
    "Home & Kitchen": (["Chef Knife", "French Press", "Cast Iron Pan", "Desk Lamp", "Throw Blanket"], (15, 120)),
    "Clothing": (["Rain Jacket", "Wool Sweater", "Running Socks", "Denim Jeans", "Linen Shirt"], (12, 140)),
    "Sports": (["Yoga Mat", "Water Bottle", "Resistance Bands", "Cycling Gloves", "Tennis Balls"], (6, 90)),
    "Toys": (["Puzzle Set", "Building Blocks", "Plush Bear", "Board Game", "Kite"], (9, 60)),
    "Beauty": (["Face Serum", "Hand Cream", "Shampoo Bar", "Lip Balm", "Sunscreen"], (5, 55)),
    "Garden": (["Pruning Shears", "Seed Kit", "Hose Nozzle", "Planter Pot", "Bird Feeder"], (7, 75)),
}  # fmt: skip
VARIANTS = ["Classic", "Pro", "Mini", "Plus"]
RETURN_REASONS = ["damaged", "wrong item", "not as described", "changed mind", "too small"]

TABLES = ("customers", "categories", "products", "orders", "order_items", "returns")
START = date(2024, 1, 1)
END = date(2026, 6, 30)


def _random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _order_date(rng: random.Random) -> date:
    # Re-draw a share of non-holiday dates so Nov/Dec end up busier.
    while True:
        d = _random_date(rng, START, END)
        if d.month in (11, 12) or rng.random() < 0.75:
            return d


def _phone(rng: random.Random, country: str) -> str:
    # The 555 block is the usual made-up prefix; these are not meant to be real numbers.
    return f"+{DIALING_CODES[country]} 555 {rng.randint(100, 999)} {rng.randint(1000, 9999)}"


def build_rows(seed: int = 42) -> dict[str, list[tuple]]:
    rng = random.Random(seed)
    # Phone numbers come from their own generator so adding them left every other value
    # (and every answer computed from the main generator) unchanged.
    phone_rng = random.Random(f"{seed}-phone")
    rows: dict[str, list[tuple]] = {name: [] for name in TABLES}

    countries = list(CITIES)
    first_signup, last_signup = START - timedelta(days=365), END - timedelta(days=30)
    for cid in range(1, 501):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        country = rng.choices(countries, weights=COUNTRY_WEIGHTS)[0]
        rows["customers"].append(
            (
                cid,
                first,
                last,
                f"{first.lower()}.{last.lower()}{cid}@example.com",
                _phone(phone_rng, country),
                country,
                rng.choice(CITIES[country]),
                _random_date(rng, first_signup, last_signup).isoformat(),
            )
        )

    product_prices: dict[int, float] = {}
    pid = 0
    for cat_id, (category, (names, (low, high))) in enumerate(CATALOG.items(), start=1):
        rows["categories"].append((cat_id, category))
        for name in names:
            for variant in rng.sample(VARIANTS, k=3):
                pid += 1
                price = round(rng.uniform(low, high), 2)
                product_prices[pid] = price
                is_active = int(rng.random() > 0.08)
                rows["products"].append((pid, cat_id, f"{name} {variant}", price, is_active))

    # A few heavy buyers and a long tail of light ones, so "top customers" has a real answer.
    customer_weights = [rng.paretovariate(1.5) for _ in rows["customers"]]
    customer_ids = [c[0] for c in rows["customers"]]
    signup = {c[0]: date.fromisoformat(c[-1]) for c in rows["customers"]}
    product_ids = list(product_prices)

    item_id = 0
    return_id = 0
    for oid in range(1, 3001):
        order_day = _order_date(rng)
        # Pick the date first, then a customer who had signed up by then, so orders
        # stay spread evenly over time instead of bunching up after late signups.
        customer_id = rng.choices(customer_ids, weights=customer_weights)[0]
        while signup[customer_id] > order_day:
            customer_id = rng.choices(customer_ids, weights=customer_weights)[0]
        age_days = (END - order_day).days
        if rng.random() < 0.06:
            status = "cancelled"
        elif age_days < 5:
            status = "processing"
        elif age_days < 14:
            status = "shipped"
        else:
            status = "delivered"
        rows["orders"].append((oid, customer_id, order_day.isoformat(), status))

        n_items = rng.choices([1, 2, 3, 4], weights=[45, 30, 15, 10])[0]
        for product_id in rng.sample(product_ids, k=n_items):
            item_id += 1
            quantity = rng.choices([1, 2, 3, 5], weights=[70, 20, 7, 3])[0]
            # Unit price drifts from list price so the agent can't just read products.price.
            unit_price = round(product_prices[product_id] * rng.uniform(0.85, 1.05), 2)
            rows["order_items"].append((item_id, oid, product_id, quantity, unit_price))

            if status == "delivered" and rng.random() < 0.05:
                return_id += 1
                refund = round(unit_price * quantity * rng.choice([1.0, 1.0, 0.5]), 2)
                returned = min(order_day + timedelta(days=rng.randint(3, 40)), END).isoformat()
                reason = rng.choice(RETURN_REASONS)
                rows["returns"].append((return_id, item_id, returned, reason, refund))

    return rows


def _holds_only(path: Path, tables: set[str]) -> bool:
    """True if `path` is an empty file or a SQLite database with exactly these tables."""
    if path.stat().st_size == 0:
        return True
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            found = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            return {name for (name,) in found} == tables
    except sqlite3.Error:
        return False


def seed_database(path: Path, seed: int = 42, force: bool = False) -> dict[str, int]:
    """Write the sample database to `path`, replacing an earlier sample database.

    Any other file already there is left alone and raises FileExistsError, unless `force`
    is set.
    """
    rows = build_rows(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not force and not _holds_only(path, set(rows)):
            raise FileExistsError(f"{path} exists and is not a sample database; not replacing it.")
        path.unlink()

    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        for table, table_rows in rows.items():
            placeholders = ", ".join("?" * len(table_rows[0]))
            conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})", table_rows)
        conn.commit()
    finally:
        conn.close()
    return {table: len(table_rows) for table, table_rows in rows.items()}
