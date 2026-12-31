"""The query encoder and the re-ranker, run by ONNX Runtime instead of PyTorch.

scripts/make_bundle.py exports both from PyTorch. ONNX Runtime only runs models, so it is far
smaller to install than PyTorch, which also has to train them.
"""

import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Encoding, Tokenizer

# These repeat the values in encoder.py and reranker.py, which cannot be imported without
# PyTorch. A test keeps them the same.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_QUERY_TOKENS = 64
MAX_PAIR_TOKENS = 96
MAX_PASSAGE_TOKENS = 512  # the most the encoder was trained with


class _Model:
    """A folder with model.onnx and tokenizer.json. Safe to call from several threads."""

    def __init__(self, folder: Path, max_tokens: int, truncation: str):
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_tokens, strategy=truncation)
        self._tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # each call stays on the thread that made it
        self._session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def _run(self, batch: Sequence[Encoding]) -> np.ndarray:
        shape = (len(batch), max(len(e.ids) for e in batch))
        inputs = {
            name: np.zeros(shape, dtype=np.int64)  # both tokenizers pad with id 0
            for name in ("input_ids", "attention_mask", "token_type_ids")
        }
        for row, encoding in enumerate(batch):
            n = len(encoding.ids)
            inputs["input_ids"][row, :n] = encoding.ids
            inputs["attention_mask"][row, :n] = 1
            inputs["token_type_ids"][row, :n] = encoding.type_ids
        return self._session.run(None, inputs)[0]


class OnnxEncoder(_Model):
    def __init__(self, folder: Path):
        super().__init__(folder, MAX_QUERY_TOKENS, "longest_first")

    def encode_query(self, query: str) -> np.ndarray:
        """One unit-length vector."""
        return self._run([self._tokenizer.encode(QUERY_PREFIX + query)])[0]


class OnnxPassageEncoder(_Model):
    """Encodes passages of filings, and the questions about them, with the same model."""

    def __init__(self, folder: Path, threads: int):
        super().__init__(folder, MAX_PASSAGE_TOKENS, "longest_first")
        self.max_tokens = MAX_PASSAGE_TOKENS
        with (folder / "model.onnx").open("rb") as file:
            self.name = hashlib.file_digest(file, "sha256").hexdigest()
        self._counter = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._counter.no_truncation()
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="encode")

    def count_tokens(self, text: str) -> int:
        """Without the two special tokens that surround every text."""
        return len(self._counter.encode(text, add_special_tokens=False).ids)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """One unit-length vector per text. Texts are never batched together, because then a
        vector's last digits would depend on which other texts were in the batch."""
        vectors = list(self._pool.map(self._encode_one, texts))
        return np.array(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode_one(QUERY_PREFIX + query)

    def _encode_one(self, text: str) -> np.ndarray:
        return self._run([self._tokenizer.encode(text)])[0]


class OnnxReranker(_Model):
    """Splits the work into small batches of similar length, run by a pool of threads.

    All searches share the pool. A lone search spreads over every core, and under load each
    core still works through efficient batches. Small batches are faster because texts are
    padded to the longest in their batch. Sizes 2 to 4 measured about the same, 50 half as fast.
    """

    def __init__(
        self, folder: Path, threads: int, batch_size: int = 3, max_tokens: int = MAX_PAIR_TOKENS
    ):
        super().__init__(folder, max_tokens, "only_second")
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="rerank")
        self._batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """One score per passage. Higher is better; only the order matters."""
        scores = np.empty(len(passages), dtype=np.float32)
        encoded = self._tokenizer.encode_batch([(query, passage) for passage in passages])
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i].ids))
        batches = [order[i : i + self._batch_size] for i in range(0, len(order), self._batch_size)]
        results = self._pool.map(lambda rows: self._run([encoded[i] for i in rows]), batches)
        for rows, values in zip(batches, results, strict=True):
            scores[rows] = values
        return scores
