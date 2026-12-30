"""Shared by tune_hybrid.py and hybrid_ablation.py: load the systems and score candidates."""

import hashlib
import json
from argparse import ArgumentParser, Namespace
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.bm25 import Hit
from hybridsearch.encoder import Encoder, EncoderConfig, embed_queries
from hybridsearch.evaluation.product_queries import Query, dev_queries, load_queries
from hybridsearch.fusion import fuse_ranks, fuse_scores
from hybridsearch.hnsw import HNSW
from hybridsearch.product_search import IndexConfig, ProductSearch, QueryConfig
from hybridsearch.reranker import BASE_MODEL, BASE_REVISION, Reranker

DEPTH = 1000  # results kept from each search system, and from any fusion of them

# The two BM25 indexes worth using, with the k1 and b that suit each. Built by tune_bm25.py.
BM25_INDEXES = {
    "short": (Path("artifacts/tuning/title+brand+color-stem"), QueryConfig(k1=0.2, b=1.0)),
    "long": (Path("artifacts/tuning/+description-stem"), QueryConfig(k1=0.4, b=1.0)),
}


def arguments(description: str) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/bm25"))
    parser.add_argument("--vector-dir", type=Path, default=Path("artifacts/vectors"))
    parser.add_argument("--hnsw-dir", type=Path, default=Path("artifacts/hnsw"))
    parser.add_argument("--reranker-dir", type=Path, default=Path("artifacts/reranker"))
    parser.add_argument("--bf16", action="store_true", help="for CPUs with AMX or AVX512-BF16")
    return parser


def load_split(args: Namespace, split: str) -> tuple[list[Query], np.ndarray]:
    """Queries and their vectors."""
    external_ids = json.loads((args.index_dir / "external_ids.json").read_text())
    if split == "test":
        queries = load_queries(args.raw_dir, "test", external_ids)
    else:
        queries = dev_queries(load_queries(args.raw_dir, "train", external_ids))
    encoder = Encoder(EncoderConfig())
    vectors = embed_queries([q.text for q in queries], args.vector_dir / f"{split}.npz", encoder)
    return queries, vectors


def search_bm25(index: str, queries: list[Query]) -> list[list[Hit]]:
    index_dir, config = BM25_INDEXES[index]
    engine = ProductSearch.load(index_dir, config)
    return [engine.search(q.text, DEPTH) for q in queries]


def search_vectors(args: Namespace, query_vectors: np.ndarray) -> list[list[Hit]]:
    hnsw = HNSW.load(args.hnsw_dir, np.load(args.vector_dir / "products.npy"))
    return [hnsw.search(v, DEPTH, ef=DEPTH) for v in query_vectors]


def product_texts(raw_dir: Path, needed: Iterable[int]) -> dict[int, str]:
    needed = set(needed)
    products = esci.iter_products(raw_dir / esci.PRODUCTS, fields=IndexConfig().fields)
    return {doc: p.text for doc, p in enumerate(products) if doc in needed}


def load_reranker(args: Namespace, name: str) -> tuple[Reranker, str]:
    """A re-ranker and a key that identifies its exact weights. "base" is the untrained model."""
    if name == "base":
        return Reranker(BASE_MODEL, BASE_REVISION, args.bf16), BASE_REVISION[:12]
    folder = args.reranker_dir / name
    with (folder / "model.safetensors").open("rb") as f:
        key = hashlib.file_digest(f, "sha256").hexdigest()[:12]
    return Reranker(folder, bf16=args.bf16), key


def score_candidates(
    args: Namespace,
    model: str,
    split: str,
    queries: list[Query],
    candidates: list[set[int]],
    texts: dict[int, str],
) -> list[dict[int, float]]:
    """Re-ranker scores for each query's candidates.

    Scoring is slow, so scores are kept on disk per split and model, and only new pairs are
    scored. The file name includes a hash of the weights, so a retrained model starts afresh.
    """
    reranker, key = load_reranker(args, model)
    path = args.reranker_dir / "scores" / f"{split}-{key}.npz"
    known: dict[tuple[int, int], float] = {}
    if path.exists():
        with np.load(path) as saved:
            pairs = zip(saved["query"].tolist(), saved["doc"].tolist(), strict=True)
            known = dict(zip(pairs, saved["score"].tolist(), strict=True))
    missing = [
        (i, doc)
        for i, docs in enumerate(candidates)
        for doc in sorted(docs)
        if (queries[i].query_id, doc) not in known
    ]
    for start in range(0, len(missing), 50_000):
        part = missing[start : start + 50_000]
        values = reranker.score_pairs(
            [queries[i].text for i, _ in part], [texts[d] for _, d in part]
        )
        for (i, doc), value in zip(part, values.tolist(), strict=True):
            known[queries[i].query_id, doc] = value
        print(f"{model}: scored {start + len(part):,} / {len(missing):,} new pairs", flush=True)
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(known), dtype=np.int64)
        values = np.array(list(known.values()), dtype=np.float32)
        np.savez(path, query=keys[:, 0], doc=keys[:, 1], score=values)
    return [
        {doc: known[q.query_id, doc] for doc in docs}
        for q, docs in zip(queries, candidates, strict=True)
    ]


def fuse(
    first: list[list[Hit]], second: list[list[Hit]], method: str, weight: float, c: float = 60
) -> list[list[Hit]]:
    """Fuse two systems' results query by query; `weight` is the first system's share."""
    weights = (weight, 1 - weight)
    return [
        (fuse_ranks(pair, weights, c) if method == "rank" else fuse_scores(pair, weights))[:DEPTH]
        for pair in zip(first, second, strict=True)
    ]
