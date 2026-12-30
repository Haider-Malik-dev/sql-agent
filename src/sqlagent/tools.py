"""Tool schemas sent to Claude and the code that executes them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from sqlagent.db import Database, DatabaseError
from sqlagent.guard import UnsafeQueryError
from sqlagent.masking import DEFAULT_PII_COLUMNS, ColumnMask, mask_value


def _object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    # Strict tool use requires every object to be closed and to list its required keys.
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_tables",
        "description": "List every table and view in the database. Call this first when you "
        "don't yet know which tables exist.",
        "strict": True,
        "input_schema": _object_schema({}),
    },
    {
        "name": "describe_table",
        "description": "Show a table's columns and types, its foreign keys and, unless turned "
        "off, a few sample rows with personal data masked. run_sql can't read a column listed as "
        "blocked. For a view, show its columns. Call "
        "this for every table or view you plan to query before writing SQL against it.",
        "strict": True,
        "input_schema": _object_schema(
            {"table_name": {"type": "string", "description": "Exact table or view name."}}
        ),
    },
    {
        "name": "run_sql",
        "description": "Run one read-only SQLite SELECT (CTEs allowed) and return the rows as "
        "JSON. Use this to get every number you report. Results are capped, so aggregate "
        "in SQL instead of fetching raw rows. If it returns an error, fix the query and retry.",
        "strict": True,
        "input_schema": _object_schema(
            {"query": {"type": "string", "description": "A single SQLite SELECT statement."}}
        ),
    },
]


class _NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DescribeTableInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table_name: str


class _RunSqlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    row_count: int | None = None
    truncated: bool = False
    sql: str | None = None


# About 10,000 tokens. The row cap alone would let 200 rows of long text through.
DEFAULT_MAX_CHARS = 40_000
# Sample rows only have to show what a column looks like.
SAMPLE_VALUE_CHARS = 200


def _to_json(payload: Any) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def _plain(value: Any) -> Any:
    return f"<{len(value):,} bytes of binary data>" if isinstance(value, bytes) else value


def _shorten(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return f"{value[:limit]}... [cut, {len(value):,} characters in all]"
    return value


def _fit(rows: list[list[Any]], max_chars: int) -> list[list[Any]]:
    """The longest run of rows from the first whose JSON fits in max_chars.

    If the first row is too long by itself, its long values are cut, so there is always
    something to go on.
    """
    used = 0
    for n, row in enumerate(rows):
        used += len(_to_json(row)) + 2  # comma and space
        if used > max_chars:
            if n:
                return rows[:n]
            return [[_shorten(value, max_chars // (2 * len(row))) for value in row]]
    return rows


class ToolBox:
    def __init__(
        self,
        db: Database,
        *,
        sample_rows: int = 3,
        pii_columns: tuple[str, ...] = DEFAULT_PII_COLUMNS,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        self.db = db
        self.sample_rows = sample_rows
        self.max_chars = max_chars
        self.mask = ColumnMask(pii_columns)

    def run(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome:
        try:
            if name == "list_tables":
                _NoInput.model_validate(tool_input)
                return self._list_tables()
            if name == "describe_table":
                return self._describe_table(_DescribeTableInput.model_validate(tool_input))
            if name == "run_sql":
                return self._run_sql(_RunSqlInput.model_validate(tool_input))
        except ValidationError as e:
            return ToolOutcome(f"Invalid input for {name}: {e}", is_error=True)
        except (DatabaseError, UnsafeQueryError) as e:
            return ToolOutcome(f"Error: {e}", is_error=True)
        return ToolOutcome(f"Unknown tool {name!r}.", is_error=True)

    def _list_tables(self) -> ToolOutcome:
        payload = {"tables": self.db.list_tables()}
        if views := self.db.list_views():
            payload["views"] = views
        return ToolOutcome(_to_json(payload), row_count=sum(map(len, payload.values())))

    def _describe_table(self, args: _DescribeTableInput) -> ToolOutcome:
        info = self.db.describe_table(args.table_name, self.sample_rows)
        if info.is_view:
            return ToolOutcome(_to_json({"view": info.name, "columns": info.columns}), row_count=0)
        payload: dict[str, Any] = {
            "table": info.name,
            "columns": info.columns,
            "foreign_keys": info.foreign_keys,
        }
        if self.sample_rows:
            masked = [c for c in info.sample_columns if self.mask.applies(info.name, c)]
            payload["sample_rows"] = [
                {
                    col: mask_value(value)
                    if col in masked
                    else _shorten(_plain(value), SAMPLE_VALUE_CHARS)
                    for col, value in zip(info.sample_columns, row, strict=True)
                }
                for row in info.sample_rows
            ]
            if masked:
                # Tell the model the stars are deliberate, not what the data looks like.
                payload["masked_columns"] = masked
            if info.samples_unreadable:
                payload["note"] = (
                    "The sample rows could not be read: they hold a value over 1 MB. "
                    "Select only the columns you need."
                )
        blocked = [c["name"] for c in info.columns if self.db.blocked.applies(info.name, c["name"])]
        if blocked:
            payload["blocked_columns"] = blocked
        return ToolOutcome(_to_json(payload), row_count=len(info.sample_rows))

    def _run_sql(self, args: _RunSqlInput) -> ToolOutcome:
        result = self.db.run_query(args.query)
        full = [[_plain(value) for value in row] for row in result.rows]
        rows = _fit(full, self.max_chars)
        payload: dict[str, Any] = {
            "columns": result.columns,
            "rows": rows,
            "row_count": len(rows),
        }
        too_long = rows != full
        if too_long and rows[0] != full[0]:
            payload["note"] = (
                f"The first row alone is over the {self.max_chars:,}-character limit, so its long "
                "values were cut and no other row is shown. Select fewer columns, or use "
                "length() or substr() on the long ones."
            )
        elif too_long:
            payload["note"] = (
                f"Output cut to the first {len(rows)} rows to stay under {self.max_chars:,} "
                "characters; more rows exist. Aggregate, or select fewer or shorter columns."
            )
        elif result.truncated:
            payload["note"] = (
                f"Output truncated to the first {self.db.max_rows} rows; more rows exist. "
                "Aggregate or add a LIMIT if you need the full picture."
            )
        return ToolOutcome(
            _to_json(payload),
            row_count=len(rows),
            truncated=result.truncated or too_long,
            sql=args.query,
        )
