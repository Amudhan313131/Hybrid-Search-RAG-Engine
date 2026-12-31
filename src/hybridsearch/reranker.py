"""A cross-encoder: reads a query and a product together and predicts how good the match is.

The encoder in encoder.py turns each text into a vector on its own, so product vectors can be
computed in advance. A cross-encoder sees both texts at once and can compare them word by word.
That is more accurate, but nothing can be computed in advance, so it only re-orders a short
list of candidates.

Needs the optional `encoder` dependencies: `uv sync --extra encoder`.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
BASE_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_TOKENS = 96  # query and product together. Passages of filings need more.


def encode_pairs(
    tokenizer, queries: Sequence[str], passages: Sequence[str], max_tokens: int = MAX_TOKENS
) -> list[dict]:
    """Tokenize each (query, passage) pair, cutting the passage if the pair is too long."""
    encoded = tokenizer(
        list(queries), list(passages), truncation="only_second", max_length=max_tokens
    )
    return [dict(zip(encoded, values, strict=True)) for values in zip(*encoded.values())]  # noqa: B905


class Reranker:
    def __init__(self, model: str | Path, revision: str | None = None, bf16: bool = False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if bf16:
            dtype = torch.bfloat16
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                model, revision=revision, dtype=dtype
            )
            .to(self.device)
            .eval()
        )

    def score_pairs(
        self, queries: Sequence[str], passages: Sequence[str], batch_size: int = 128
    ) -> np.ndarray:
        """Score queries[i] against passages[i]. Higher is better; only the order matters."""
        out = np.empty(len(queries), dtype=np.float32)
        if len(queries) == 0:
            return out
        pairs = encode_pairs(self._tokenizer, queries, passages)
        # Pairs in a batch are padded to the longest one, so group similar lengths.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i]["input_ids"]))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = self._tokenizer.pad([pairs[i] for i in rows], return_tensors="pt")
            with torch.inference_mode():
                logits = self._model(**batch.to(self.device)).logits[:, 0]
            out[rows] = logits.float().cpu().numpy()
        return out

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        return self.score_pairs([query] * len(passages), passages)
