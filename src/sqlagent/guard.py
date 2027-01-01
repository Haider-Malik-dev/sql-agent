"""Static checks on model-written SQL before it reaches the database."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


class UnsafeQueryError(ValueError):
    pass


# Longer than any query the agent needs; parsing a 300,000-character IN list takes seconds.
MAX_QUERY_CHARS = 20_000

# Node types that must never appear anywhere in the tree, even nested inside a CTE.
_FORBIDDEN = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.Pragma,
    exp.Command,
    exp.Into,
)

# Functions that load code or touch the file system. Python's sqlite3 already refuses or
# lacks them, but naming them here gives the model a clear reason. db.py's authorizer
# blocks the same names inside SQLite.
FORBIDDEN_FUNCTIONS = frozenset(
    {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}
)

# Statement keywords that should never show up as a bare (unquoted) name in a SELECT. When
# sqlglot reads one as a name, it has parsed the text differently from SQLite: for example
# "SELECT 1 --\nDELETE FROM t" becomes a column aliased DELETE. Quoting the name passes.
_STATEMENT_KEYWORDS = frozenset(
    {
        "alter",
        "attach",
        "create",
        "delete",
        "detach",
        "drop",
        "insert",
        "pragma",
        "update",
        "vacuum",
    }
)


def check_select_only(sql: str) -> None:
    """Raise UnsafeQueryError unless `sql` is exactly one read-only SELECT (or WITH ... SELECT)."""
    if not sql.strip():
        raise UnsafeQueryError("Query is empty.")
    if len(sql) > MAX_QUERY_CHARS:
        raise UnsafeQueryError(
            f"Query is {len(sql):,} characters; the limit is {MAX_QUERY_CHARS:,}. "
            "Filter with a join or a subquery instead of listing values."
        )

    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except (SqlglotError, RecursionError) as e:
        # TokenError (an unterminated string, say) is not a ParseError, so catch the base class.
        raise UnsafeQueryError(f"Could not parse SQL: {e}") from e

    # A trailing comment after the last semicolon comes back as an empty Semicolon node.
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if len(statements) != 1:
        raise UnsafeQueryError(f"Expected exactly one statement, got {len(statements)}.")

    statement = statements[0]
    # Allowlist the root: plain SELECTs (CTEs hang off the Select node) and set operations.
    if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        kind = statement.key.upper()
        raise UnsafeQueryError(f"Only SELECT queries are allowed, got {kind}.")

    for node in statement.walk():
        if isinstance(node, _FORBIDDEN):
            raise UnsafeQueryError(f"Query contains a forbidden {node.key.upper()} clause.")
        if isinstance(node, exp.Anonymous) and node.name.lower() in FORBIDDEN_FUNCTIONS:
            # Only calls: `FROM edit` reads a table that happens to have a function's name.
            raise UnsafeQueryError(f"The function {node.name}() is not allowed.")
        if isinstance(node, (exp.Anonymous, exp.Table)):
            _check_not_pragma(node.name)
        elif (
            isinstance(node, exp.Identifier)
            and not node.quoted
            and node.name.lower() in _STATEMENT_KEYWORDS
        ):
            raise UnsafeQueryError(
                f"Unexpected keyword {node.name.upper()} in the query. Only one SELECT "
                "statement is allowed; quote it if it is really a column or table name."
            )


def _check_not_pragma(name: str) -> None:
    # pragma_table_info(...) parses as a function, pragma_database_list as a table.
    if name.lower().startswith("pragma_"):
        raise UnsafeQueryError(
            f"PRAGMA functions such as {name} are not allowed; "
            "use list_tables and describe_table for the schema."
        )


def generated_column_sources(create_table: str) -> dict[str, set[str]]:
    """The names used in the expression of each generated column, all in lower case.

    Empty if sqlglot can't read the statement, so callers should treat a generated column that
    is missing here as one that could hold anything.
    """
    try:
        statement = sqlglot.parse_one(create_table, read="sqlite")
    except (SqlglotError, RecursionError):
        return {}
    return {
        column.name.lower(): {name.name.lower() for name in computed.find_all(exp.Identifier)}
        for column in statement.find_all(exp.ColumnDef)
        for computed in column.find_all(
            exp.ComputedColumnConstraint, exp.GeneratedAsIdentityColumnConstraint
        )
    }
