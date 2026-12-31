"""Check on the real filings that changing documents one by one equals indexing from scratch.

Starts from a copy of the full index and really changes it: 4 filings are deleted and 4 are
replaced by shortened versions. Halfway, the results are compared with one large index built from
the same chunks by the code of Part 1. Then every change is undone, and the results are compared
with the index that was built from scratch. "Equal" means the same passages, in the same order,
with exactly the same scores.

Also times the changes and the searches, and compares exact vector search with HNSW.
Writes benchmarks/results/filings_updates.json. Needs `hybridsearch index-filings`.
"""

import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from hybridsearch.bm25 import BM25
from hybridsearch.bundle import fetch
from hybridsearch.cli import FILING_INDEX_DIR, FILINGS_DIR, SERVICE_DIR
from hybridsearch.hnsw import HNSW
from hybridsearch.inverted_index import build_index
from hybridsearch.onnx_models import OnnxPassageEncoder
from hybridsearch.rag.filing_index import FilingIndex, title_of
from hybridsearch.rag.financebench import load_questions
from hybridsearch.tokenize import tokenize

RESULTS = Path(__file__).parent / "results" / "filings_updates.json"
SEED = 0
K = 100


class RememberQueries:
    """Encodes each question once, so that timings show the search alone."""

    def __init__(self, encoder: OnnxPassageEncoder):
        self._encoder = encoder
        self._vectors: dict[str, np.ndarray] = {}
        self.name, self.max_tokens = encoder.name, encoder.max_tokens
        self.count_tokens, self.encode_passages = encoder.count_tokens, encoder.encode_passages

    def encode_query(self, query: str) -> np.ndarray:
        if query not in self._vectors:
            self._vectors[query] = self._encoder.encode_query(query)
        return self._vectors[query]


def shorten(source: Path, target: Path) -> None:
    """The first half of the pages, as if an earlier version of the filing."""
    document, half = pdfium.PdfDocument(source), pdfium.PdfDocument.new()
    half.import_pages(document, range(len(document) // 2))
    half.save(target)


def timed(action, *args) -> float:
    start = time.perf_counter()
    action(*args)
    return time.perf_counter() - start


def equal_to_one_big_index(index: FilingIndex, questions: list[str]) -> dict[str, int]:
    chunks = [(s.doc_id, i, c.text) for s in index.segments for i, c in enumerate(s.chunks)]
    big = BM25(
        build_index(
            (str(row), tokenize(f"{title_of(doc_id)}\n{text}", stem=True))
            for row, (doc_id, _, text) in enumerate(chunks)
        )
    )
    equal = sum(
        [(p.doc_id, p.number, p.score) for p in index.search_bm25(question, K)]
        == [(*chunks[h.doc_id][:2], h.score) for h in big.search(tokenize(question, stem=True), K)]
        for question in questions
    )
    return {"questions": len(questions), "bm25_equal": equal}


def milliseconds(search, questions: list[str]) -> dict[str, float]:
    times = [1000 * timed(search, question) for question in questions]
    return {"p50": float(np.median(times)), "p99": float(np.percentile(times, 99))}


def main() -> None:
    questions = [q.text for q in load_questions(FILINGS_DIR)]
    encoder = RememberQueries(
        OnnxPassageEncoder(fetch(SERVICE_DIR, only="encoder/") / "encoder", os.cpu_count())
    )
    scratch = FilingIndex(FILING_INDEX_DIR, encoder)
    pdfs = {path.stem: path for path in (FILINGS_DIR / "pdfs").glob("*.pdf")}
    if {s.doc_id for s in scratch.segments} != set(pdfs):
        raise SystemExit("run `hybridsearch index-filings` first")
    chosen = random.Random(SEED).sample(sorted(pdfs), 8)
    deleted, replaced = chosen[:4], chosen[4:]
    seconds: dict[str, dict[str, float]] = {}

    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(FILING_INDEX_DIR, Path(folder) / "index")
        index = FilingIndex(Path(folder) / "index", encoder)
        seconds["delete"] = {d: timed(index.remove, d) for d in deleted}
        for doc_id in replaced:
            shorten(pdfs[doc_id], Path(folder) / f"{doc_id}.pdf")
        seconds["update_to_first_half"] = {
            d: timed(index.add, Path(folder) / f"{d}.pdf") for d in replaced
        }
        halfway = equal_to_one_big_index(index, questions)
        halfway["different_from_full_index"] = sum(
            index.search_bm25(q, K) != scratch.search_bm25(q, K) for q in questions
        )
        seconds["add"] = {d: timed(index.add, pdfs[d]) for d in reversed(deleted)}
        seconds["update_to_full"] = {d: timed(index.add, pdfs[d]) for d in replaced}
        restored = {
            "questions": len(questions),
            "bm25_equal": sum(
                index.search_bm25(q, K) == scratch.search_bm25(q, K) for q in questions
            ),
            "vectors_equal": sum(
                index.search_vectors(q, K) == scratch.search_vectors(q, K) for q in questions
            ),
        }

    vectors = np.concatenate([s.vectors for s in scratch.segments])
    start = time.perf_counter()
    hnsw = HNSW.build(vectors)
    build_seconds = time.perf_counter() - start
    queries = {q: encoder.encode_query(q) for q in questions}
    hnsw.search(queries[questions[0]])  # compile first
    exact = {q: set(np.argsort(-(vectors @ v), kind="stable")[:10]) for q, v in queries.items()}
    recall = [
        len(exact[q] & {h.doc_id for h in hnsw.search(v, 10)}) / 10 for q, v in queries.items()
    ]
    result = {
        "seed": SEED,
        "top_k": K,
        "chunks": len(vectors),
        "halfway_against_one_big_index": halfway,
        "restored_against_built_from_scratch": restored,
        "seconds": seconds,
        "search_ms": {
            "bm25_top_100": milliseconds(lambda q: scratch.search_bm25(q, K), questions),
            "vectors_exact_top_100": milliseconds(
                lambda q: scratch.search_vectors(q, K), questions
            ),
            "vectors_hnsw_top_100": milliseconds(lambda q: hnsw.search(queries[q], K), questions),
        },
        "hnsw": {"build_seconds": build_seconds, "recall@10": float(np.mean(recall))},
    }
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
