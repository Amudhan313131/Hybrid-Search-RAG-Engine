"""Shared by the filing retrieval benchmarks: indexes to compare, and page-level scoring.

Search works on chunks, but the datasets say which *page* holds the answer. So a ranked list of
chunks becomes a ranked list of pages, each at the position of its best chunk.
"""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from hybridsearch.bm25 import Hit
from hybridsearch.evaluation.pages import Page
from hybridsearch.onnx_models import OnnxPassageEncoder, OnnxReranker
from hybridsearch.rag.filing_index import FilingConfig, FilingIndex, Joined, title_of
from hybridsearch.rag.financebench import Question
from hybridsearch.rag.search import Filing, FilingSearch

FILINGS = Path("data/filings")
FINQA = Path("data/finqa")
INDEXES = Path("artifacts/filing-indexes")
MODELS = Path("artifacts/filing-models")
ENCODER = MODELS / "encoder"
RESULTS = Path(__file__).parent / "results"
# The first run on FinanceBench failed, and the questions about these companies were read to find
# out why. So they count as dev questions. The other 15 companies' 50 questions are the test.
DEV_COMPANIES = {
    "3M",
    "AMD",
    "Activision Blizzard",
    "Amazon",
    "Amcor",
    "American Water Works",
    "Best Buy",
    "Boeing",
    "Corning",
    "General Mills",
    "Johnson & Johnson",
    "Kraft Heinz",
    "MGM Resorts",
    "Nike",
    "PepsiCo",
    "Pfizer",
    "Verizon",
}
MAX_PAIR_TOKENS = 384  # question and passage together, for the re-ranker


def open_index(pdfs: Path, chunk_tokens: int = 128, with_title: bool = True) -> FilingIndex:
    """The index of a folder of PDFs with these settings, built or updated if needed."""
    encoder = OnnxPassageEncoder(ENCODER, os.cpu_count() or 1)
    name = f"{pdfs.parent.name}-{pdfs.name}-{chunk_tokens}{'' if with_title else '-untitled'}"
    folder = INDEXES / encoder.name[:8] / name
    index = FilingIndex(folder, encoder, FilingConfig(chunk_tokens, with_title))
    counts: dict[str, int] = {}
    index.sync(pdfs, lambda _, action: counts.update({action: counts.get(action, 0) + 1}))
    print(f"{name}: {counts}", flush=True)
    return index


class Reranker:
    """Scores chunks of a joined index, each together with its title."""

    def __init__(self, model: str, joined: Joined):
        self._joined = joined
        self._model = OnnxReranker(MODELS / model, os.cpu_count() or 1, max_tokens=MAX_PAIR_TOKENS)

    def scores(self, question: str, hits: Sequence[Hit]) -> dict[int, float]:
        found = [self._joined.chunks[hit.doc_id] for hit in hits]
        texts = [f"{title_of(doc_id)}\n{chunk.text}" for doc_id, _, chunk in found]
        scores = self._model.score(question, texts)
        return {hit.doc_id: float(s) for hit, s in zip(hits, scores, strict=True)}


def finqa_search() -> FilingSearch:
    """Search over FinQA's pages with the settings chosen on its dev questions."""
    how, weight = json.loads((RESULTS / "filing_tuning.json").read_text())["chosen"][
        "fusion"
    ].split(", vectors ")
    if how != "scores":
        raise NotImplementedError("the search only fuses scores")
    return FilingSearch(open_index(FINQA / "pdfs"), vector_weight=float(weight))


def split_of(question: Question, filings: Mapping[str, Filing]) -> str:
    return "dev" if filings[question.doc_id].company in DEV_COMPANIES else "test"


def pages_of(joined: Joined, rows: Sequence[int]) -> list[Page]:
    """Distinct pages in order of their best chunk."""
    found = (joined.chunks[row] for row in rows)
    return list(dict.fromkeys((doc_id, chunk.page) for doc_id, _, chunk in found))


def rows_of(hits: Sequence[Hit]) -> list[int]:
    return [hit.doc_id for hit in hits]
