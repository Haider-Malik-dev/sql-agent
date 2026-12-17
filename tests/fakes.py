"""Scripted stand-in for the Anthropic client, so the agent loop can be tested offline."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import BetaMessage

_ids = itertools.count(1)


def make_message(
    content: list[dict[str, Any]],
    stop_reason: str,
    stop_details: dict[str, Any] | None = None,
) -> BetaMessage:
    # Built through the real SDK model so attribute names used by the agent are checked too.
    return BetaMessage.model_validate(
        {
            "id": f"msg_{next(_ids)}",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


def tool_turn(*calls: tuple[str, dict[str, Any]]) -> BetaMessage:
    blocks = [
        {"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": name, "input": tool_input}
        for name, tool_input in calls
    ]
    return make_message(blocks, "tool_use")


def text_turn(text: str, stop_reason: str = "end_turn") -> BetaMessage:
    return make_message([{"type": "text", "text": text}], stop_reason)


class FakeAnthropic:
    """Replays scripted responses in order and records every request it receives."""

    def __init__(self, responses: list[BetaMessage | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> BetaMessage:
        # Copy the list: the agent keeps appending to the same history object.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.responses:
            raise AssertionError("agent made more model calls than the test scripted")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
