"""The one place that talks to the Anthropic API. Tests swap in a fake client here."""

from __future__ import annotations

from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

from sqlagent.config import DEFAULT_MODEL, Effort

# Opts into server-side refusal fallback: if the model declines, the API re-runs the
# request on a fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ClaudeClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
        client: Any = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            # The SDK retries 429/5xx and connection errors itself (max_retries=2 by default).
            client = anthropic.Anthropic()
            # Without credentials the SDK only fails at request time, with a TypeError.
            if client.api_key is None and client.auth_token is None and client.credentials is None:
                raise LLMError("No Anthropic credentials found: set ANTHROPIC_API_KEY.", 401)
        self._client = client

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> BetaMessage:
        try:
            return self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
                tools=tools,
                output_config={"effort": self.effort},
                # System prompt and tools are identical on every step, so cache the prefix.
                cache_control={"type": "ephemeral"},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise LLMError("Authentication failed: check ANTHROPIC_API_KEY.", 401) from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limited by the Anthropic API, even after retries.", 429) from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Request rejected by the API: {e.message}", 400) from e
        except anthropic.APIStatusError as e:
            raise LLMError(
                f"Anthropic API error {e.status_code}: {e.message}", e.status_code
            ) from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"Could not reach the Anthropic API: {e}") from e
