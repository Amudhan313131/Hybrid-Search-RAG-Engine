"""Evaluate product search on ESCI, under two protocols that are never mixed.

Re-ranking (ESCI Task 1): order only the products labelled for each query. This is the
setting of published ESCI results.

Retrieval: search the whole catalogue. This is the real problem, but only about 20
products per query are labelled, so a good product nobody labelled counts as a miss.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.bm25 import top_k
from hybridsearch.evaluation.metrics import judged_share, ndcg, random_ndcg, recall
from hybridsearch.inverted_index import InvertedIndex
from hybridsearch.product_search import ProductSearch, QueryConfig

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
# Amazon's evaluation script (ranking/prepare_trec_eval_files.py plus the trec_eval flags
# in launch-predictions-task1.sh) swaps the gains of S and C. Its published nDCG of 0.83
# was scored this way, so we need these gains to compare with it, and only for that.
PUBLISHED_GAINS = {"E": 1.0, "S": 0.01, "C": 0.1, "I": 0.0}

DEV_SIZE = 2000


@dataclass(frozen=True)
class Query:
    query_id: int
    text: str
    labels: dict[int, str]  # doc id -> E, S, C or I

    def gains(self, table: dict[str, float] = GAINS) -> dict[int, float]:
        return {doc: table[label] for doc, label in self.labels.items()}


def load_queries(raw_dir: Path, split: str, external_ids: list[str]) -> list[Query]:
    """Load queries in query-id order, with labels keyed by the index's doc ids."""
    doc_of = {product_id: doc for doc, product_id in enumerate(external_ids)}
    table = esci.load_judgements(raw_dir / esci.EXAMPLES, split)
    texts: dict[int, str] = {}
    labels: dict[int, dict[int, str]] = defaultdict(dict)
    for query_id, text, product_id, label in zip(
        *(table[c].to_pylist() for c in ("query_id", "query", "product_id", "esci_label")),
        strict=True,
    ):
        texts[query_id] = text
        labels[query_id][doc_of[product_id]] = label
    return [Query(q, texts[q], labels[q]) for q in sorted(texts)]


def dev_queries(train: list[Query]) -> list[Query]:
    """The fixed part of train used for tuning. Later models must not train on it."""
    chosen = np.random.default_rng(0).choice(len(train), DEV_SIZE, replace=False)
    return [train[i] for i in sorted(chosen)]


def rerank(query: Query, label_scores: np.ndarray) -> list[int]:
    """Order the labelled products by score, breaking ties at random.

    `label_scores` holds one score per labelled product, in doc-id order.

    Catalogue order is not neutral: on the train queries it alone scores 0.007 nDCG above
    random. Breaking ties by doc id would credit the system for that. Seeding by query id
    keeps the shuffle the same on every run.
    """
    docs = np.array(sorted(query.labels))
    shuffle = np.random.default_rng(query.query_id).permutation(len(docs))
    return docs[shuffle][np.argsort(-label_scores[shuffle], kind="stable")].tolist()


def measure(query: Query, label_scores: np.ndarray, retrieved: list[int]) -> dict[str, float]:
    """All metrics for one query, from any search system."""
    gains, published = query.gains(), query.gains(PUBLISHED_GAINS)
    exact = {doc for doc, label in query.labels.items() if label == "E"}
    reranked = rerank(query, label_scores)
    return {
        "rerank_ndcg": ndcg(reranked, gains),
        "rerank_ndcg@10": ndcg(reranked, gains, 10),
        "rerank_ndcg_published_gains": ndcg(reranked, published),
        "random_ndcg": random_ndcg(gains),
        "random_ndcg@10": random_ndcg(gains, 10),
        "random_ndcg_published_gains": random_ndcg(published),
        "retrieval_ndcg@10": ndcg(retrieved, gains, 10),
        # The same, after removing results that have no label. The plain score punishes a
        # system for finding products nobody labelled, and this one ignores them. The truth
        # is somewhere between, so a gain that shows in both is safer to believe.
        "condensed_ndcg@10": ndcg([doc for doc in retrieved if doc in gains], gains, 10),
        "recall@10": recall(retrieved, exact, 10),
        "recall@100": recall(retrieved, exact, 100),
        "recall@1000": recall(retrieved, exact, 1000),
        "judged@10": judged_share(retrieved, gains, 10),
    }


def evaluate_query(engine: ProductSearch, query: Query) -> dict[str, float]:
    scores = engine.scores(query.text)
    retrieved = [hit.doc_id for hit in top_k(scores, 1000)]
    return measure(query, scores[sorted(query.labels)], retrieved)


@lru_cache(maxsize=1)
def _open_index(index_dir: Path) -> InvertedIndex:
    return InvertedIndex.load(index_dir, mmap=True)


def _evaluate_chunk(
    index_dir: Path, stem: bool, config: QueryConfig, queries: list[Query]
) -> list[dict[str, float]]:
    engine = ProductSearch(_open_index(index_dir), stem, config)
    return [evaluate_query(engine, q) for q in queries]


def evaluate(
    pool: ProcessPoolExecutor,
    index_dir: Path,
    stem: bool,
    configs: list[QueryConfig],
    queries: list[Query],
    chunk: int = 250,
) -> list[dict[str, np.ndarray]]:
    """Per-query metrics for each config, in query order."""
    jobs = [
        [
            pool.submit(_evaluate_chunk, index_dir, stem, config, queries[i : i + chunk])
            for i in range(0, len(queries), chunk)
        ]
        for config in configs
    ]
    results = []
    for futures in jobs:
        rows = [row for future in futures for row in future.result()]
        results.append({name: np.array([row[name] for row in rows]) for name in rows[0]})
    return results


def worker_pool(workers: int) -> ProcessPoolExecutor:
    # "spawn" behaves the same on Linux, macOS and Windows.
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
