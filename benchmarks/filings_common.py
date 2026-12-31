"""Shared by the filing retrieval benchmarks: indexes to compare, and page-level scoring.

Search works on chunks, but the datasets say which *page* holds the answer. So a ranked list of
chunks becomes a ranked list of pages, each at the position of its best chunk.
"""

import json
import os
from collections.abc import Sequence
from pathlib import Path

from hybridsearch.bm25 import BM25, Hit
from hybridsearch.evaluation.pages import Page
from hybridsearch.fusion import fuse_ranks, fuse_scores
from hybridsearch.onnx_models import OnnxPassageEncoder, OnnxReranker
from hybridsearch.rag.filing_index import FilingConfig, FilingIndex, Joined, title_of
from hybridsearch.tokenize import tokenize

FILINGS = Path("data/filings")
FINQA = Path("data/finqa")
INDEXES = Path("artifacts/filing-indexes")
MODELS = Path("artifacts/filing-models")
ENCODER = MODELS / "encoder"
RESULTS = Path(__file__).parent / "results"
DEPTH = 200  # chunks taken from each search
MAX_PAIR_TOKENS = 384  # question and passage together, for the re-ranker


def open_index(
    pdfs: Path, encoder: OnnxPassageEncoder, chunk_tokens: int = 256, with_title: bool = True
) -> FilingIndex:
    """The index of a folder of PDFs with these settings, built or updated if needed."""
    name = f"{pdfs.parent.name}-{pdfs.name}-{chunk_tokens}{'' if with_title else '-untitled'}"
    folder = INDEXES / encoder.name[:8] / name
    index = FilingIndex(folder, encoder, FilingConfig(chunk_tokens, with_title))
    counts: dict[str, int] = {}
    index.sync(pdfs, lambda _, action: counts.update({action: counts.get(action, 0) + 1}))
    print(f"{name}: {counts}", flush=True)
    return index


def make_encoder(folder: Path) -> OnnxPassageEncoder:
    return OnnxPassageEncoder(folder, os.cpu_count() or 1)


class FilingSearch:
    """Every step of the search over one folder of PDFs, with the settings chosen on dev."""

    def __init__(self, pdfs: Path, chunk_tokens: int | None = None, with_title: bool = True):
        tuned = json.loads((RESULTS / "filing_tuning.json").read_text())["chosen"]
        self.encoder = make_encoder(ENCODER)
        size = chunk_tokens or tuned["chunk_tokens"]
        self.index = open_index(pdfs, self.encoder, size, with_title)
        self.joined = self.index.joined
        self._bm25 = BM25(self.joined.bm25.index, tuned["k1"], tuned["b"])
        how, weight = tuned["fusion"].split(", vectors ")
        self._fuse = {"scores": fuse_scores, "ranks": fuse_ranks}[how]
        self._weights = (1 - float(weight), float(weight))
        self._rerankers: dict[str, OnnxReranker] = {}

    def bm25(self, question: str) -> list[Hit]:
        return self._bm25.search(tokenize(question, stem=True), DEPTH)

    def vectors(self, question: str) -> list[Hit]:
        return self.joined.nearest(self.encoder.encode_query(question), DEPTH)

    def fused(self, question: str) -> list[Hit]:
        return self.fuse(self.bm25(question), self.vectors(question))

    def fuse(self, by_words: list[Hit], by_vector: list[Hit]) -> list[Hit]:
        return self._fuse([by_words, by_vector], self._weights)

    def rerank_scores(self, model: str, question: str, hits: Sequence[Hit]) -> dict[int, float]:
        if model not in self._rerankers:
            self._rerankers[model] = OnnxReranker(
                MODELS / model, os.cpu_count() or 1, max_tokens=MAX_PAIR_TOKENS
            )
        found = [self.joined.chunks[hit.doc_id] for hit in hits]
        texts = [f"{title_of(doc_id)}\n{chunk.text}" for doc_id, _, chunk in found]
        scores = self._rerankers[model].score(question, texts)
        return {hit.doc_id: float(s) for hit, s in zip(hits, scores, strict=True)}


def pages_of(joined: Joined, rows: Sequence[int]) -> list[Page]:
    """Distinct pages in order of their best chunk."""
    found = (joined.chunks[row] for row in rows)
    return list(dict.fromkeys((doc_id, chunk.page) for doc_id, _, chunk in found))


def rows_of(hits: Sequence[Hit]) -> list[int]:
    return [hit.doc_id for hit in hits]
