"""BM25 against vector search on the ESCI test split, with 95% confidence intervals.

Vector search is measured twice: exact, which shows what the encoder can do, and through our
HNSW index, which shows how much of that the approximation loses. Also counts the Exact
products that only one of BM25 and vector search finds, which is the case for combining them.

Needs `hybridsearch build`, `hybridsearch embed` and benchmarks/hnsw_curve.py first. Writes
benchmarks/results/product_retrieval.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hybridsearch.encoder import Encoder, EncoderConfig, embed_queries
from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import dev_queries, load_queries, measure
from hybridsearch.hnsw import HNSW, exact_search
from hybridsearch.product_search import ProductSearch, QueryConfig

RESULTS = Path(__file__).parent / "results"
SHOWN = (
    "retrieval_ndcg@10",
    "recall@10",
    "recall@100",
    "recall@1000",
    "judged@10",
    "rerank_ndcg",
    "rerank_ndcg_published_gains",
)
DEPTH = 1000


def recall_of_union(query, first: list[int], second: list[int], depth: int) -> dict[str, float]:
    """Shares of the Exact products found in the top `depth` by both, by one, or by either."""
    exact = {doc for doc, label in query.labels.items() if label == "E"}
    a, b = exact.intersection(first[:depth]), exact.intersection(second[:depth])
    n = len(exact) or float("nan")
    return {"both": len(a & b) / n, "only_bm25": len(a - b) / n, "only_vector": len(b - a) / n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/bm25"))
    parser.add_argument("--vector-dir", type=Path, default=Path("artifacts/vectors"))
    parser.add_argument("--hnsw-dir", type=Path, default=Path("artifacts/hnsw"))
    args = parser.parse_args()

    bm25 = ProductSearch.load(args.index_dir, QueryConfig())
    if args.split == "test":
        queries = load_queries(args.raw_dir, "test", bm25.index.external_ids)
    else:
        queries = dev_queries(load_queries(args.raw_dir, "train", bm25.index.external_ids))
    query_vectors = embed_queries(
        [q.text for q in queries],
        args.vector_dir / f"{args.split}.npz",
        Encoder(EncoderConfig()),
    )
    vectors = np.load(args.vector_dir / "products.npy")
    hnsw = HNSW.load(args.hnsw_dir, vectors)
    nearest = exact_search(vectors, query_vectors, DEPTH)

    rows = {"bm25": [], "vector_exact": [], "vector_hnsw": []}
    overlap = []
    for query, vector, exact_hits in zip(queries, query_vectors, nearest.tolist(), strict=True):
        docs = sorted(query.labels)
        lexical = bm25.scores(query.text)
        lexical_hits = [h.doc_id for h in bm25.search(query.text, DEPTH)]
        semantic = vectors[docs] @ vector
        hnsw_hits = [h.doc_id for h in hnsw.search(vector, DEPTH, ef=DEPTH)]
        rows["bm25"].append(measure(query, lexical[docs], lexical_hits))
        rows["vector_exact"].append(measure(query, semantic, exact_hits))
        rows["vector_hnsw"].append(measure(query, semantic, hnsw_hits))
        overlap.append(recall_of_union(query, lexical_hits, exact_hits, 100))

    def column(system: str, name: str) -> np.ndarray:
        return np.array([row[name] for row in rows[system]])

    def ci(values) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(values)]

    result = {
        "split": args.split,
        "queries": len(queries),
        **{system: {name: ci(column(system, name)) for name in SHOWN} for system in rows},
        "vector_exact_minus_bm25": {
            name: ci(column("vector_exact", name) - column("bm25", name)) for name in SHOWN
        },
        "vector_hnsw_minus_exact": {
            name: ci(column("vector_hnsw", name) - column("vector_exact", name)) for name in SHOWN
        },
        "exact_products_in_top_100": {
            name: ci([row[name] for row in overlap]) for name in overlap[0]
        },
    }
    if args.split == "test":
        (RESULTS / "product_retrieval.json").write_text(json.dumps(result, indent=2) + "\n")

    systems = ("bm25", "vector_exact", "vector_hnsw", "vector_exact_minus_bm25")
    print(f"{len(queries)} {args.split} queries\n\n| | " + " | ".join(systems) + " |")
    print("|---" * (len(systems) + 1) + "|")
    for name in SHOWN:
        cells = (result[system][name] for system in systems)
        print(
            f"| {name} | " + " | ".join(f"{m:.3f} [{a:.3f}, {b:.3f}]" for m, a, b in cells) + " |"
        )
    print("\nExact products in the top 100:", result["exact_products_in_top_100"])


if __name__ == "__main__":
    main()
