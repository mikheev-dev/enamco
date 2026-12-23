"""The only module that talks to Claude."""

import logging
from collections import defaultdict
from dataclasses import dataclass

import anthropic
from anthropic.types import Message

logger = logging.getLogger(__name__)


class LlmError(Exception):
    """Claude gave no answer, even after the SDK's retries. The file cannot be processed."""


@dataclass
class TokenUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


class LlmClient:
    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        """The caller closes `client`, which also carries the retry settings."""
        self._client = client
        self.usage: defaultdict[str, TokenUsage] = defaultdict(TokenUsage)

    async def create(self, *, model: str, **params: object) -> Message:
        """One Messages API request; `params` go to the SDK as they are."""
        try:
            response = await self._client.messages.create(model=model, **params)
        except anthropic.AnthropicError as error:
            # The error text may echo the request, so only its kind is passed on.
            reason = type(error).__name__
            if isinstance(error, anthropic.APIStatusError):
                reason = f"{reason} (HTTP {error.status_code})"
            raise LlmError(f"Claude request failed: {reason}") from error
        self._count(model, response)
        return response

    def reset_usage(self) -> None:
        self.usage.clear()

    def log_usage(self, source: str) -> None:
        for model, used in self.usage.items():
            logger.info(
                "Tokens for %s, %s: calls=%d input=%d output=%d cache_write=%d cache_read=%d",
                source,
                model,
                used.calls,
                used.input_tokens,
                used.output_tokens,
                used.cache_write_tokens,
                used.cache_read_tokens,
            )

    def _count(self, model: str, response: Message) -> None:
        used = self.usage[model]
        used.calls += 1
        used.input_tokens += response.usage.input_tokens
        used.output_tokens += response.usage.output_tokens
        used.cache_write_tokens += response.usage.cache_creation_input_tokens or 0
        used.cache_read_tokens += response.usage.cache_read_input_tokens or 0
