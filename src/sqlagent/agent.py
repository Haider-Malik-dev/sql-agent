"""The agent loop: call Claude, run the tools it asks for, feed results back, repeat."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from anthropic.types.beta import BetaMessage

from sqlagent.llm import ClaudeClient, LLMError
from sqlagent.tools import TOOL_DEFINITIONS, ToolBox
from sqlagent.trace import RunResult, StepTrace, ToolCallTrace, append_jsonl

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You answer questions about the data in a SQLite database by querying it.

How to work:
- Use the tools. Start with list_tables, then describe_table for each table you need, \
before writing any SQL against it.
- Get every number you report from run_sql. Never estimate or invent figures.
- If run_sql returns an error, read it, fix the query and try again.
- Do the aggregation in SQL. Results are capped at a few hundred rows.
- The database is read-only and only single SELECT statements (CTEs allowed) are accepted.
- SQLite has no date type. Look at the sample rows to see how a date is stored before you \
filter on it: strftime() reads ISO-8601 text, and Unix time only with the 'unixepoch' modifier.

When you have the answer, reply in plain prose: lead with the direct answer and the key \
numbers, then state any assumption you made (for example, which rows you left out). Keep it short. Don't paste the SQL; it is shown to the user separately.
"""

ToolCallback = Callable[[int, ToolCallTrace], None]


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _text_of(response: BetaMessage) -> str:
    return "\n".join(block.text for block in response.content if block.type == "text").strip()


class SQLAgent:
    def __init__(
        self,
        llm: ClaudeClient,
        toolbox: ToolBox,
        *,
        max_steps: int = 12,
        trace_path: Path | None = None,
        on_tool_call: ToolCallback | None = None,
    ) -> None:
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.trace_path = trace_path
        self.on_tool_call = on_tool_call
        # Persists across ask() calls so `sqlagent chat` can handle follow-up questions.
        self.history: list[dict[str, Any]] = []

    def ask(self, question: str) -> RunResult:
        start = time.perf_counter()
        checkpoint = len(self.history)
        self.history.append({"role": "user", "content": question})
        result = RunResult(question=question, answer="", status="max_steps", model=self.llm.model)

        try:
            self._loop(result)
        except LLMError as e:
            result.status = "error"
            result.error = str(e)
        except KeyboardInterrupt:
            # The steps so far have been paid for, so they are still reported and logged.
            result.status = "cancelled"
            result.error = "Stopped with Ctrl+C before there was an answer."

        if result.status != "answered":
            # An unfinished run can end on a tool_use with no matching tool_result, which the
            # API would reject on the next turn. Drop the whole exchange instead.
            del self.history[checkpoint:]

        result.duration_ms = _elapsed_ms(start)
        if self.trace_path is not None:
            try:
                append_jsonl(self.trace_path, result)
            except OSError as e:
                # The answer has been paid for; losing its log line shouldn't lose it too.
                log.warning("Could not write the trace to %s: %s", self.trace_path, e)
        return result

    def _loop(self, result: RunResult) -> None:
        for step in range(1, self.max_steps + 1):
            call_start = time.perf_counter()
            response = self.llm.create(
                system=SYSTEM_PROMPT, messages=self.history, tools=TOOL_DEFINITIONS
            )
            trace = StepTrace(
                step=step,
                stop_reason=response.stop_reason,
                model=response.model,
                llm_ms=_elapsed_ms(call_start),
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
            result.trace.append(trace)
            result.usage.add(response.usage)
            # response.model is the model that actually served the turn, which differs
            # from the requested one if the refusal fallback kicked in.
            result.model = response.model

            # Append the full content, not just the text: thinking and fallback blocks
            # have to be sent back unchanged on the next request.
            self.history.append({"role": "assistant", "content": response.content})

            match response.stop_reason:
                case "tool_use":
                    tool_results = self._run_tools(response, trace, result)
                    if not tool_results:
                        result.status = "error"
                        result.error = "Model stopped for tool_use but sent no tool calls."
                        return
                    # Every result from this turn goes back in a single user message.
                    self.history.append({"role": "user", "content": tool_results})
                case "pause_turn":
                    # Re-sending the history as-is lets the server resume the paused turn.
                    continue
                case "end_turn" | "stop_sequence":
                    result.status = "answered"
                    result.answer = _text_of(response)
                    return
                case "max_tokens":
                    result.status = "max_tokens"
                    result.answer = _text_of(response)
                    result.error = f"Response cut off at max_tokens={self.llm.max_tokens}."
                    return
                case "refusal":
                    result.status = "refusal"
                    result.answer = _text_of(response) or "The model declined to answer."
                    details = response.stop_details
                    result.error = (
                        f"Refused (category={details.category}): {details.explanation}"
                        if details is not None
                        else "Refused with no details."
                    )
                    return
                case other:
                    result.status = "error"
                    result.error = f"Unhandled stop reason: {other!r}"
                    return

        result.status = "max_steps"
        result.error = f"No final answer after {self.max_steps} steps."

    def _run_tools(
        self, response: BetaMessage, trace: StepTrace, result: RunResult
    ) -> list[dict[str, Any]]:
        tool_results: list[dict[str, Any]] = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            start = time.perf_counter()
            outcome = self.toolbox.run(block.name, block.input)
            call = ToolCallTrace(
                tool=block.name,
                input=block.input,
                duration_ms=_elapsed_ms(start),
                row_count=outcome.row_count,
                truncated=outcome.truncated,
                error=outcome.content if outcome.is_error else None,
            )
            trace.tool_calls.append(call)
            if outcome.sql is not None:
                result.sql.append(outcome.sql)
            if self.on_tool_call is not None:
                self.on_tool_call(trace.step, call)

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": outcome.content,
                    # Errors go back to the model rather than raising, so it can fix its SQL.
                    "is_error": outcome.is_error,
                }
            )
        return tool_results
