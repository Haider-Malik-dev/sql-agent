"""Static checks on model-written SQL before it reaches the database."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class UnsafeQueryError(ValueError):
    pass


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


def check_select_only(sql: str) -> None:
    """Raise UnsafeQueryError unless `sql` is exactly one read-only SELECT (or WITH ... SELECT)."""
    if not sql.strip():
        raise UnsafeQueryError("Query is empty.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except ParseError as e:
        raise UnsafeQueryError(f"Could not parse SQL: {e}") from e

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
