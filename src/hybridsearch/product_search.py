"""BM25 search over the product catalogue: build an index on disk, then query it by text."""

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.bm25 import BM25, Hit, top_k
from hybridsearch.inverted_index import InvertedIndex, build_index
from hybridsearch.tokenize import STOP_WORDS, tokenize


@dataclass(frozen=True)
class IndexConfig:
    """Choices fixed when the index is built. Changing one means rebuilding.

    The defaults here and in QueryConfig were tuned on train queries by
    benchmarks/tune_bm25.py; a test keeps them in step with its results.
    """

    fields: tuple[str, ...] = ("product_title", "product_brand", "product_color")
    stem: bool = True


@dataclass(frozen=True)
class QueryConfig:
    """Choices that can change per query, with no rebuild."""

    k1: float = 0.2
    b: float = 1.0
    drop_stop_words: bool = True


def build_product_index(raw_dir: Path, index_dir: Path, config: IndexConfig) -> dict:
    """Build and save an index, returning its size and build time."""
    start = time.perf_counter()
    products = esci.iter_products(raw_dir / esci.PRODUCTS, fields=config.fields)
    index = build_index((p.product_id, tokenize(p.text, config.stem)) for p in products)
    seconds = time.perf_counter() - start
    index.save(index_dir)
    # Saved beside the index so queries are always tokenized the way documents were.
    (index_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    stats = {
        "documents": index.n_docs,
        "terms": len(index.vocab),
        "postings": index.n_postings,
        "tokens": int(index.doc_lens.sum()),
        "build_seconds": round(seconds, 1),
        "bytes_on_disk": sum(
            f.stat().st_size for f in index_dir.iterdir() if f.name != "stats.json"
        ),
    }
    (index_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


class ProductSearch:
    def __init__(self, index: InvertedIndex, stem: bool, config: QueryConfig):
        self.index = index
        self._stem = stem
        self._drop_stop_words = config.drop_stop_words
        self._bm25 = BM25(index, k1=config.k1, b=config.b)

    @classmethod
    def load(cls, index_dir: Path, config: QueryConfig, mmap: bool = False) -> "ProductSearch":
        stem = json.loads((index_dir / "config.json").read_text())["stem"]
        return cls(InvertedIndex.load(index_dir, mmap), stem, config)

    def query_terms(self, query: str) -> list[str]:
        if self._drop_stop_words:
            kept = [t for t in tokenize(query) if t not in STOP_WORDS]
            if kept:  # a query made only of stop words ("the who") is left alone
                query = " ".join(kept)
        return tokenize(query, self._stem)

    def scores(self, query: str) -> np.ndarray:
        return self._bm25.scores(self.query_terms(query))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return top_k(self.scores(query), k)

    def product_ids(self, hits: Sequence[Hit]) -> list[str]:
        return [self.index.external_ids[h.doc_id] for h in hits]
