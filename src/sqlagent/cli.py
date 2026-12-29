from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from sqlagent.agent import SQLAgent
from sqlagent.config import Settings
from sqlagent.db import Database, DatabaseError
from sqlagent.evals import EvalAborted, EvalSetError, QuestionResult, load_questions, run_eval
from sqlagent.llm import ClaudeClient, LLMError
from sqlagent.seed import seed_database
from sqlagent.tools import ToolBox
from sqlagent.trace import RunResult, ToolCallTrace

# Console.print reads [square brackets] as markup, so anything that comes from the model, the
# database or the user goes through escape() first.
console = Console()

# Row cap for scoring eval answers: far above the agent's own cap, so results compare whole.
EVAL_MAX_ROWS = 10_000


def _one_line(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def print_tool_call(step: int, call: ToolCallTrace) -> None:
    arg = call.input.get("query") or call.input.get("table_name") or ""
    if call.error:
        detail = f"[red]{escape(_one_line(call.error))}[/red]"
    else:
        rows = f"{call.row_count} rows" if call.row_count is not None else ""
        detail = f"[dim]{rows}{' (truncated)' if call.truncated else ''}[/dim]"
    console.print(
        f"[cyan]{step:>2}[/cyan] [bold]{call.tool}[/bold] {escape(_one_line(arg))}  "
        f"{detail} [dim]{call.duration_ms:.0f} ms[/dim]"
    )


def print_result(result: RunResult) -> None:
    style = "green" if result.status == "answered" else "yellow"
    answer = escape(result.answer or "(no answer)")
    console.print(Panel(answer, title=result.status, border_style=style))
    if result.error:
        console.print(f"[yellow]{escape(result.error)}[/yellow]")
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


def _build_llm(settings: Settings) -> ClaudeClient:
    return ClaudeClient(
        model=settings.model, effort=settings.effort, max_tokens=settings.max_tokens
    )


def _build_agent(
    settings: Settings, db: Database, verbose: bool = True, llm: ClaudeClient | None = None
) -> SQLAgent:
    llm = llm or _build_llm(settings)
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
    try:
        counts = seed_database(settings.db_path, seed=args.seed, force=args.force)
    except FileExistsError as e:
        console.print(f"[red]{escape(str(e))} Use --force to overwrite it.[/red]")
        return 2
    table = Table(title=f"Seeded {escape(str(settings.db_path))}")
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


def print_eval_result(index: int, total: int, result: QuestionResult) -> None:
    verdict = "[green]pass[/green]" if result.correct else "[red]fail[/red]"
    console.print(
        f"[cyan]{index:>2}/{total}[/cyan] {result.id:<28} {verdict}  "
        f"{result.steps} steps  {result.input_tokens:,} in / {result.output_tokens:,} out  "
        f"[dim]{result.duration_ms / 1000:.1f}s[/dim]"
    )
    if result.reason:
        console.print(f"       [dim]{escape(_one_line(result.reason, 90))}[/dim]")


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    try:
        questions = load_questions(args.questions)
    except EvalSetError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return 2
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = wanted - {q.id for q in questions}
        if unknown:
            console.print(f"[red]Unknown question ids: {escape(', '.join(sorted(unknown)))}[/red]")
            return 2
        questions = [q for q in questions if q.id in wanted]

    # Fails here, before any question runs, if there are no credentials.
    llm = _build_llm(settings)
    with (
        _open_db(settings) as agent_db,
        Database(settings.db_path, EVAL_MAX_ROWS, settings.query_timeout_s) as score_db,
    ):
        done = 0

        def report(result: QuestionResult) -> None:
            nonlocal done
            done += 1
            print_eval_result(done, len(questions), result)

        try:
            summary = run_eval(
                questions,
                lambda: _build_agent(settings, agent_db, verbose=False, llm=llm),
                score_db,
                on_result=report,
            )
        except (EvalSetError, EvalAborted) as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return 2

    console.print(f"accuracy  {summary.correct}/{summary.total} ({summary.accuracy:.1%})")
    console.print(f"steps     {summary.mean_steps:.1f} per question on average")
    console.print(
        f"tokens    {summary.input_tokens:,} input / {summary.output_tokens:,} output "
        f"({summary.cache_read_input_tokens:,} cached)"
    )
    console.print(f"model     {summary.model}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        console.print(f"[dim]wrote {escape(str(args.out))}[/dim]")
    if args.min_accuracy is not None and summary.accuracy < args.min_accuracy:
        console.print(f"[red]accuracy below --min-accuracy {args.min_accuracy:.0%}[/red]")
        return 1
    return 0


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1 (use 0.8 for 80%)")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sqlagent", description="Ask questions about a SQLite database in plain English."
    )
    parser.add_argument("--db", type=Path, help="SQLite file (default: $SQLAGENT_DB)")
    parser.add_argument("--max-steps", type=int, help="cap on model calls per question")
    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed", help="build the sample e-commerce database")
    seed.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    seed.add_argument(
        "--force", action="store_true", help="overwrite a file that isn't a sample database"
    )
    seed.set_defaults(func=cmd_seed)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="interactive session with follow-up questions")
    chat.set_defaults(func=cmd_chat)

    ev = sub.add_parser("eval", help="score the agent on a question set (calls the API)")
    ev.add_argument(
        "--questions", type=Path, help="TOML question set (default: the built-in shop set)"
    )
    ev.add_argument("--only", help="comma-separated question ids to run")
    ev.add_argument("--out", type=Path, help="write the full report as JSON")
    ev.add_argument(
        "--min-accuracy", type=_fraction, help="exit 1 if accuracy is below this (0 to 1)"
    )
    ev.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    # A redirected stdout on Windows uses a legacy code page that can't hold every character
    # an answer may contain, and the JSON output should be UTF-8 anyway.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
    except ValidationError as e:
        console.print(f"[red]Invalid configuration in environment:[/red]\n{escape(str(e))}")
        return 2
    if args.db is not None:
        settings.db_path = args.db
    if args.max_steps is not None:
        settings.max_steps = args.max_steps
    try:
        return args.func(args, settings)
    except (DatabaseError, LLMError) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())
