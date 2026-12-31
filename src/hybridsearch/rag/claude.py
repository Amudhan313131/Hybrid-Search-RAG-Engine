"""Claude, through Anthropic's own client library."""

import json
import time
from typing import Any

import anthropic

from hybridsearch.rag.llm import LanguageModelError, Reply

# US dollars per million tokens, input and output, for prompts of at most 100,000 tokens.
# From https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-31.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
}
ANSWER_MODEL = "claude-haiku-5-5"  # decision 49
_MAX_TOKENS = 16_000  # thinking and answer together


class Claude:
    """Reads the key from the environment variable ANTHROPIC_API_KEY."""

    def __init__(
        self, model: str, effort: str = "medium", client: anthropic.Anthropic | None = None
    ):
        self._input_price, self._output_price = PRICES[model]
        self._model = model
        self._effort = effort
        # The library itself retries twice after a dropped connection, a rate limit or an overload.
        self._client = client or anthropic.Anthropic(timeout=120)
        self.name = f"{model}, effort {effort}"

    def reply(self, system: str, prompt: str, schema: dict[str, Any]) -> Reply:
        start = time.perf_counter()
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": self._effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except anthropic.APIStatusError as error:
            raise LanguageModelError(f"HTTP {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:  # includes timeouts
            raise LanguageModelError(f"no connection: {error}") from error
        # Anything else means a refusal, or JSON that was cut off or does not fit the schema.
        if response.stop_reason != "end_turn":
            raise LanguageModelError(f"stopped early: {response.stop_reason}")
        # Thinking blocks can come first, so take the last block of text.
        text = next(block.text for block in reversed(response.content) if block.type == "text")
        used = response.usage
        cost = used.input_tokens * self._input_price + used.output_tokens * self._output_price
        return Reply(
            json.loads(text),
            used.input_tokens,
            used.output_tokens,
            cost / 1e6,
            time.perf_counter() - start,
        )
