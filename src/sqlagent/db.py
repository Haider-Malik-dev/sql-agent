"""Read-only access to the SQLite database, with row and time limits."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlagent.guard import check_select_only


class DatabaseError(Exception):
    pass


class QueryTimeoutError(DatabaseError):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool


@dataclass
class TableInfo:
    name: str
    columns: list[dict[str, Any]]
    foreign_keys: list[dict[str, str]]
    sample_columns: list[str]
    sample_rows: list[tuple[Any, ...]]


class Database:
    def __init__(self, path: Path, max_rows: int = 200, timeout_s: float = 5.0) -> None:
        if not path.exists():
            raise DatabaseError(f"Database not found at {path}. Run `sqlagent seed` first.")
        self.path = path
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        # mode=ro makes SQLite itself refuse writes, whatever the SQL guard lets through.
        self._conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def list_tables(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [r[0] for r in rows]

    def describe_table(self, table: str) -> TableInfo:
        if table not in self.list_tables():
            raise DatabaseError(f"Unknown table {table!r}. Call list_tables to see what exists.")

        columns = [
            {"name": name, "type": col_type, "nullable": not notnull, "primary_key": bool(pk)}
            for name, col_type, notnull, pk in self._conn.execute(
                'SELECT name, type, "notnull", pk FROM pragma_table_info(?)', (table,)
            )
        ]
        foreign_keys = [
            {"column": src, "references": f"{ref_table}.{ref_col}"}
            for src, ref_table, ref_col in self._conn.execute(
                'SELECT "from", "table", "to" FROM pragma_foreign_key_list(?)', (table,)
            )
        ]
        # Safe to interpolate: the name was checked against sqlite_master above.
        cursor = self._conn.execute(f'SELECT * FROM "{table}" LIMIT 3')
        sample_columns = [d[0] for d in cursor.description]
        return TableInfo(table, columns, foreign_keys, sample_columns, cursor.fetchall())

    def run_query(self, sql: str) -> QueryResult:
        check_select_only(sql)

        deadline = time.monotonic() + self.timeout_s
        # SQLite calls this every N VM instructions; a non-zero return aborts the query.
        self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            cursor = self._conn.execute(sql)
            rows = cursor.fetchmany(self.max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise QueryTimeoutError(
                    f"Query cancelled after {self.timeout_s:g}s. "
                    "Narrow it down with filters or aggregate earlier."
                ) from e
            raise DatabaseError(str(e)) from e
        except sqlite3.Error as e:
            raise DatabaseError(str(e)) from e
        finally:
            self._conn.set_progress_handler(None, 0)

        columns = [d[0] for d in cursor.description or []]
        return QueryResult(columns, rows[: self.max_rows], truncated=len(rows) > self.max_rows)
