"""Masking for personal data in the sample rows that describe_table shows the model."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEFAULT_PII_COLUMNS = ("customers.email", "customers.phone")


def parse_column_rules(rules: Iterable[str]) -> tuple[str, ...]:
    """Normalise `table.column` / `*.column` rules, rejecting anything else."""
    parsed = []
    for rule in rules:
        table, dot, column = rule.strip().lower().partition(".")
        if not (dot and table and column) or "." in column:
            raise ValueError(f"PII column {rule!r} must look like table.column or *.column")
        parsed.append(f"{table}.{column}")
    return tuple(parsed)


class ColumnMask:
    """Decides which columns to mask and how. SQLite names are case-insensitive."""

    def __init__(self, rules: Iterable[str] = DEFAULT_PII_COLUMNS) -> None:
        self.rules = frozenset(parse_column_rules(rules))

    def also(self, columns: Iterable[str]) -> ColumnMask:
        """A mask for `columns` too. They come from the database, so any name is allowed."""
        mask = ColumnMask(())
        mask.rules = self.rules | {column.lower() for column in columns}
        return mask

    def applies(self, table: str, column: str) -> bool:
        column = column.lower()
        return f"{table.lower()}.{column}" in self.rules or f"*.{column}" in self.rules


def mask_value(value: Any) -> Any:
    """Hide a value but keep its shape, which is what the model needs from a sample.

    Emails keep their first character and the domain; anything else keeps its punctuation
    and last two characters, so a phone number still reads as a phone number.
    """
    if value is None:
        return None
    text = str(value)
    local, at, domain = text.rpartition("@")
    if at and local:
        return f"{local[0]}***@{domain}"
    to_hide = sum(ch.isalnum() for ch in text)
    if to_hide > 4:
        to_hide -= 2
    masked = []
    for ch in text:
        if ch.isalnum() and to_hide:
            masked.append("*")
            to_hide -= 1
        else:
            masked.append(ch)
    return "".join(masked)
