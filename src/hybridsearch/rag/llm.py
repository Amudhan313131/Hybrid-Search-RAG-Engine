"""What the rest of the code needs from a language model, whichever company runs it."""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]  # follows the schema that was asked for
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float


class LanguageModelError(Exception):
    """The model gave no usable reply: it refused, was cut off, or could not be reached."""


class LanguageModel(Protocol):
    name: str

    def reply(self, system: str, prompt: str, schema: dict[str, Any]) -> Reply: ...
