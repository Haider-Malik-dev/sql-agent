"""Read-only access to the SQLite database, with row and time limits."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlagent.guard import FORBIDDEN_FUNCTIONS, check_select_only, generated_column_sources
from sqlagent.masking import ColumnMask

# Largest string or blob SQLite will build or return. Stops zeroblob(1e9) and friends from
# allocating gigabytes in a single step, which the timeout can't interrupt.
MAX_VALUE_BYTES = 1_000_000
# LIKE compares the pattern at every position of the text, in one step that the timeout can't
# interrupt either. SQLite's own limit of 50,000 lets a single comparison run for minutes.
MAX_LIKE_PATTERN_BYTES = 1_000

# What model-written SQL may do once SQLite has compiled it: read tables and call functions.
_ALLOWED_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE})


def _authorize(action: int, arg1: str | None, arg2: str | None, *_: object) -> int:
    """SQLite authorizer for untrusted queries: deny anything that isn't a plain read.

    SQLite calls this while compiling a statement, so it sees what SQLite actually parsed,
    not what sqlglot thought the text meant. Denials include ATTACH, DETACH, transactions,
    every kind of write, and PRAGMA (and pragma_* table functions) with one exception.
    """
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        # For SQLITE_FUNCTION, arg2 is the function name.
        name = (arg2 or "").lower()
        return sqlite3.SQLITE_DENY if name in FORBIDDEN_FUNCTIONS else sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 == "data_version" and arg2 is None:
        # A full-text (FTS5) table reads this change counter whenever it is searched. It is
        # the one PRAGMA allowed, only without an argument, and it can't change anything.
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _decode(raw: bytes) -> str:
    """Text as UTF-8, or as Windows-1252 if it isn't.

    SQLite stores whatever bytes it is given, and a database filled from an old Windows
    export often holds cp1252. Python's default is to fail the whole query on the first
    such value, which no rewritten query can fix.
    """
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _find(name: str, names: list[str]) -> str | None:
    """The stored spelling of a table or view name. To SQLite, Orders and orders are one."""
    return next((stored for stored in names if stored.lower() == name.lower()), None)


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
    samples_error: str | None = None
    is_view: bool = False


class Database:
    def __init__(
        self,
        path: Path,
        max_rows: int = 200,
        timeout_s: float = 5.0,
        blocked_columns: tuple[str, ...] = (),
    ) -> None:
        """`blocked_columns` are `table.column` rules, as for masking, that run_query can't read."""
        if not path.exists():
            raise DatabaseError(f"Database not found at {path}. Run `sqlagent seed` first.")
        self.path = path
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        # mode=ro makes SQLite itself refuse writes, whatever the SQL guard lets through.
        try:
            self._conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        except sqlite3.Error as e:
            raise DatabaseError(f"Could not open {path}: {e}") from e
        try:
            # Connecting doesn't read the file, so a file of some other kind fails here.
            self.list_tables()
        except DatabaseError as e:
            self.close()
            raise DatabaseError(f"Could not open {path}: {e.__cause__}") from e
        # mode=ro doesn't cover ATTACH (which creates the file if it is missing) or
        # VACUUM INTO (which writes a full copy of the database anywhere). Both need an
        # attached-database slot, so allowing zero turns them off at the connection.
        self._conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        self._conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        self._conn.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, MAX_LIKE_PATTERN_BYTES)
        self._conn.text_factory = _decode
        self.blocked = self.mask_for(blocked_columns)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def list_tables(self) -> list[str]:
        return self._names("table")

    def list_views(self) -> list[str]:
        return self._names("view")

    def _names(self, kind: str) -> list[str]:
        # SQLite keeps names that start with "sqlite_" for itself. In LIKE a bare _ stands for
        # any character, which would leave out a table called sqlitestats too.
        rows = self._read_schema(
            "SELECT name FROM sqlite_master "
            "WHERE type = ? AND name NOT LIKE 'sqlite^_%' ESCAPE '^' ORDER BY name",
            kind,
        )
        return [r[0] for r in rows]

    def _read_schema(self, sql: str, name: str) -> list[tuple[Any, ...]]:
        """Run one of this module's own queries, which ask about the table or kind `name`.

        Opening the file is no guarantee that they work: another program can lock it for a
        write in the middle of a run.
        """
        try:
            return self._conn.execute(sql, (name,)).fetchall()
        except sqlite3.Error as e:
            raise DatabaseError(f"Could not read the schema: {e}") from e

    def mask_for(self, rules: Iterable[str]) -> ColumnMask:
        """The rules, plus the generated columns that are worked out from a column they name.

        A generated column such as lower(email) holds the same personal data. SQLite reads it
        as a column of its own, so neither the authorizer nor the name gives it away.
        """
        mask = ColumnMask(rules)
        if not mask.rules:
            return mask
        copies: list[str] = []
        for table in self.list_tables():
            sources = self._column_sources(table)
            covered = {column for column in sources if mask.applies(table, column)}
            # A generated column can be worked out from another one, so go round until no more
            # are found.
            while more := {c for c, used in sources.items() if c not in covered and used & covered}:
                covered |= more
            copies += [f"{table}.{column}" for column in covered]
        return mask.also(copies)

    def _column_sources(self, table: str) -> dict[str, set[str]]:
        """The columns each column is worked out from, in lower case: none unless it is generated."""
        try:
            rows = self._read_schema("SELECT name, hidden FROM pragma_table_xinfo(?)", table)
        except DatabaseError as e:
            if "no such module" in str(e):
                return {}  # A virtual table whose extension is missing. No query can read it.
            raise
        columns = {name.lower() for name, _ in rows}
        generated = {name.lower() for name, hidden in rows if hidden in (2, 3)}
        sources: dict[str, set[str]] = {name: set() for name in columns}
        if generated:
            ((sql,),) = self._read_schema(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", table
            )
            found = generated_column_sources(sql)
            # An expression that can't be read could use any column.
            sources |= {name: found.get(name, columns) for name in generated}
        return sources

    def describe_table(self, table: str, sample_rows: int = 3) -> TableInfo:
        if view := _find(table, self.list_views()):
            return self._describe_view(view)
        found = _find(table, self.list_tables())
        if found is None:
            raise DatabaseError(f"Unknown table {table!r}. Call list_tables to see what exists.")
        table = found

        # Unlike table_info, table_xinfo includes generated columns. It also has the hidden
        # columns of full-text tables (hidden = 1), which SELECT * doesn't return.
        columns = [
            {"name": name, "type": col_type, "nullable": not notnull, "primary_key": bool(pk)}
            for name, col_type, notnull, pk in self._read_schema(
                'SELECT name, type, "notnull", pk FROM pragma_table_xinfo(?) WHERE hidden <> 1',
                table,
            )
        ]
        foreign_keys = [
            {"column": src, "references": self._referenced(ref_table, ref_col, seq)}
            for src, ref_table, ref_col, seq in self._read_schema(
                'SELECT "from", "table", "to", seq FROM pragma_foreign_key_list(?)', table
            )
        ]
        # Safe to interpolate: the name comes from sqlite_master.
        quoted = table.replace('"', '""')
        try:
            cursor = self._conn.execute(f'SELECT * FROM "{quoted}" LIMIT ?', (sample_rows,))
            samples = cursor.fetchall()
        except sqlite3.Error as e:
            # The columns are still enough to write a query with.
            too_big = isinstance(e, sqlite3.DataError)
            reason = "they hold a value over 1 MB" if too_big else str(e)
            return TableInfo(table, columns, foreign_keys, [], [], samples_error=reason)
        sample_columns = [d[0] for d in cursor.description]
        return TableInfo(table, columns, foreign_keys, sample_columns, samples)

    def _describe_view(self, view: str) -> TableInfo:
        """A view's columns, without sample rows.

        Masking goes by table and column name, and a view can show a masked column under
        another name, so its rows can't be masked reliably.
        """
        try:
            rows = self._read_schema("SELECT name, type FROM pragma_table_info(?)", view)
        except DatabaseError as e:
            # A view can outlive a table it reads from.
            raise DatabaseError(f"The view {view!r} can't be used: {e.__cause__}") from e
        columns = [{"name": name, "type": col_type} for name, col_type in rows]
        return TableInfo(view, columns, [], [], [], is_view=True)

    def _referenced(self, table: str, column: str | None, position: int) -> str:
        if column is None:
            # `REFERENCES customers` with no column means the primary key of customers.
            key = self._read_schema(
                "SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk", table
            )
            if position >= len(key):
                return table
            column = key[position][0]
        return f"{table}.{column}"

    def run_query(self, sql: str) -> QueryResult:
        check_select_only(sql)
        return self._execute_untrusted(sql)

    def _execute_untrusted(self, sql: str) -> QueryResult:
        """Run SQL under the authorizer, timeout and row cap. Callers check it first."""
        # SQLite sees the interrupt at the next row. A progress handler is only called every so
        # many instructions, which is hundreds of rows, and each can take long to work out.
        timer = threading.Timer(self.timeout_s, self._conn.interrupt)
        refused: list[str] = []
        views = self.list_views() if self.blocked.rules else []

        def authorize(
            action: int, arg1: str | None, arg2: str | None, schema: str | None, view: str | None
        ) -> int:
            # For SQLITE_READ, the arguments are the table and column that hold the data, even
            # if the query goes through an alias or a view.
            if action == sqlite3.SQLITE_READ and self.blocked.applies(arg1 or "", arg2 or ""):
                through = f" (which the view {view} reads)" if view in views else ""
                refused.append(f"{arg1}.{arg2}{through}")
                return sqlite3.SQLITE_DENY
            return _authorize(action, arg1, arg2)

        # Only for this query: describe_table's own pragma_table_info calls need PRAGMA.
        self._conn.set_authorizer(authorize)
        timer.start()
        try:
            with closing(self._conn.cursor()) as cursor:
                cursor.execute(sql)
                rows = cursor.fetchmany(self.max_rows + 1)
                columns = [d[0] for d in cursor.description or []]
        except sqlite3.DatabaseError as e:
            if refused:
                raise DatabaseError(
                    f"{refused[0]} holds personal data and can't be used in a query, not even in "
                    "a filter. Name the columns you need instead of using *, and use the tables "
                    "instead of a view that includes it."
                ) from e
            if "interrupted" in str(e):
                raise QueryTimeoutError(
                    f"Query cancelled after {self.timeout_s:g}s. "
                    "Narrow it down with filters or aggregate earlier."
                ) from e
            if "not authorized" in str(e):
                raise DatabaseError(
                    "SQLite refused the query (not authorized): only reads from tables "
                    "and ordinary functions are allowed."
                ) from e
            raise DatabaseError(str(e)) from e
        except sqlite3.Error as e:  # raised by the module itself, not by SQLite
            raise DatabaseError(str(e)) from e
        finally:
            # Wait for the timer too, so that it can't interrupt the next query instead.
            timer.cancel()
            timer.join()
            self._conn.set_authorizer(None)

        return QueryResult(columns, rows[: self.max_rows], truncated=len(rows) > self.max_rows)
