"""The whole search pipeline: BM25 and vector search, fused, then re-ranked."""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybridsearch.catalogue import Catalogue, CatalogueEntry
from hybridsearch.fusion import fuse_scores, rerank_top
from hybridsearch.hnsw import HNSW
from hybridsearch.product_search import ProductSearch, QueryConfig


@dataclass(frozen=True)
class HybridConfig:
    """Chosen on dev queries by benchmarks/tune_hybrid.py; a test keeps them in step."""

    bm25: QueryConfig = QueryConfig(k1=0.4, b=1.0)  # for the index that includes descriptions
    candidates: int = 1000  # results taken from each of BM25 and vector search
    bm25_weight: float = 0.6  # vector search gets the rest
    rerank_depth: int = 50
    rerank_weight: float = 0.6  # the fused score gets the rest


class HybridSearch:
    """Safe to use from several threads."""

    def __init__(
        self, lexical: ProductSearch, semantic: HNSW, catalogue: Catalogue, encoder, reranker,
        config: HybridConfig = HybridConfig(),
    ):  # fmt: skip
        sizes = {lexical.index.n_docs, len(semantic.graph.levels), len(catalogue)}
        if len(sizes) != 1:
            raise ValueError(f"the parts cover different numbers of products: {sorted(sizes)}")
        self.catalogue = catalogue
        self._lexical = lexical
        self._semantic = semantic
        self._encoder = encoder
        self._reranker = reranker
        self._config = config

    @classmethod
    def load(cls, folder: Path, threads: int) -> "HybridSearch":
        """Load a folder made by bundle.fetch. All searches share `threads` re-ranking threads."""
        from hybridsearch.onnx_models import OnnxEncoder, OnnxReranker  # optional dependency

        config = HybridConfig()
        return cls(
            ProductSearch.load(folder / "bm25", config.bm25, mmap=True),
            HNSW.load(folder / "hnsw", np.load(folder / "vectors.npy", mmap_mode="r")),
            Catalogue(folder / "products.arrow"),
            OnnxEncoder(folder / "encoder"),
            OnnxReranker(folder / "reranker", threads),
            config,
        )

    def search_ids(self, query: str, rerank: bool = True) -> tuple[list[int], dict[str, float]]:
        """All candidates as doc ids, best first, and the milliseconds each step took."""
        config = self._config
        took: dict[str, float] = {}
        clock = time.perf_counter()

        def lap(step: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            took[step] = (now - clock) * 1000
            clock = now

        vector = self._encoder.encode_query(query)
        lap("encode")
        lexical = self._lexical.search(query, config.candidates)
        lap("bm25")
        semantic = self._semantic.search(vector, config.candidates, ef=config.candidates)
        lap("hnsw")
        hits = fuse_scores([lexical, semantic], [config.bm25_weight, 1 - config.bm25_weight])
        lap("fuse")
        if not rerank:
            return [h.doc_id for h in hits], took
        top = [h.doc_id for h in hits[: config.rerank_depth]]
        scores = self._reranker.score(query, [p.text for p in self.catalogue.get(top)])
        by_id = dict(zip(top, scores.tolist(), strict=True))
        ranked = rerank_top(hits, by_id, config.rerank_depth, config.rerank_weight)
        lap("rerank")
        return ranked, took

    def search(
        self, query: str, k: int = 10, rerank: bool = True
    ) -> tuple[list[CatalogueEntry], dict[str, float]]:
        ids, took = self.search_ids(query, rerank)
        return self.catalogue.get(ids[:k]), took
