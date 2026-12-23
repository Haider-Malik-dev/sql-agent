from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from sqlagent.agent import SQLAgent
from sqlagent.config import Settings
from sqlagent.db import Database, DatabaseError
from sqlagent.llm import ClaudeClient, LLMError
from sqlagent.seed import seed_database
from sqlagent.tools import ToolBox
from sqlagent.trace import RunResult, ToolCallTrace

console = Console()


def _one_line(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def print_tool_call(step: int, call: ToolCallTrace) -> None:
    arg = call.input.get("query") or call.input.get("table_name") or ""
    if call.error:
        detail = f"[red]{_one_line(call.error)}[/red]"
    else:
        rows = f"{call.row_count} rows" if call.row_count is not None else ""
        detail = f"[dim]{rows}{' (truncated)' if call.truncated else ''}[/dim]"
    console.print(
        f"[cyan]{step:>2}[/cyan] [bold]{call.tool}[/bold] {_one_line(arg)}  "
        f"{detail} [dim]{call.duration_ms:.0f} ms[/dim]"
    )


def print_result(result: RunResult) -> None:
    style = "green" if result.status == "answered" else "yellow"
    console.print(Panel(result.answer or "(no answer)", title=result.status, border_style=style))
    if result.error:
        console.print(f"[yellow]{result.error}[/yellow]")
    for i, sql in enumerate(result.sql, start=1):
        label = "SQL" if len(result.sql) == 1 else f"SQL {i}/{len(result.sql)}"
        console.print(f"[dim]{label}[/dim]")
        console.print(Syntax(sql.strip(), "sql", word_wrap=True))
    usage = result.usage
    console.print(
        f"[dim]{len(result.trace)} steps, {usage.input_tokens:,} input / "
        f"{usage.output_tokens:,} output tokens "
        f"({usage.cache_read_input_tokens:,} cached), "
        f"{result.duration_ms / 1000:.1f}s, model {result.model}[/dim]"
    )


def _build_agent(settings: Settings, db: Database, verbose: bool = True) -> SQLAgent:
    llm = ClaudeClient(model=settings.model, effort=settings.effort, max_tokens=settings.max_tokens)
    return SQLAgent(
        llm,
        _toolbox(settings, db),
        max_steps=settings.max_steps,
        trace_path=settings.trace_path,
        on_tool_call=print_tool_call if verbose else None,
    )


def _toolbox(settings: Settings, db: Database) -> ToolBox:
    return ToolBox(db, sample_rows=settings.sample_rows, pii_columns=settings.pii_columns)


def _open_db(settings: Settings) -> Database:
    return Database(settings.db_path, settings.max_rows, settings.query_timeout_s)


def cmd_seed(args: argparse.Namespace, settings: Settings) -> int:
    counts = seed_database(settings.db_path, seed=args.seed)
    table = Table(title=f"Seeded {settings.db_path}")
    table.add_column("table")
    table.add_column("rows", justify="right")
    for name, count in counts.items():
        table.add_row(name, f"{count:,}")
    console.print(table)
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    with _open_db(settings) as db:
        agent = _build_agent(settings, db, verbose=not args.json)
        if args.json:
            result = agent.ask(args.question)
            print(result.model_dump_json(indent=2))
        else:
            with console.status("Working..."):
                result = agent.ask(args.question)
            print_result(result)
    return 0 if result.status == "answered" else 1


def cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    with _open_db(settings) as db:
        agent = _build_agent(settings, db)
        console.print("[dim]Ask about the shop's data. Empty line or 'exit' to quit.[/dim]")
        while True:
            try:
                question = console.input("[bold]> [/bold]").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"", "exit", "quit"}:
                break
            with console.status("Working..."):
                result = agent.ask(question)
            print_result(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sqlagent", description="Ask questions about a SQLite database in plain English."
    )
    parser.add_argument("--db", type=Path, help="SQLite file (default: $SQLAGENT_DB)")
    parser.add_argument("--max-steps", type=int, help="cap on model calls per question")
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed", help="build the sample e-commerce database")
    seed.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    seed.set_defaults(func=cmd_seed)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="interactive session with follow-up questions")
    chat.set_defaults(func=cmd_chat)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
    except ValidationError as e:
        console.print(f"[red]Invalid configuration in environment:[/red]\n{e}")
        return 2
    if args.db is not None:
        settings.db_path = args.db
    if args.max_steps is not None:
        settings.max_steps = args.max_steps
    try:
        return args.func(args, settings)
    except (DatabaseError, LLMError) as e:
        console.print(f"[red]{e}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())
