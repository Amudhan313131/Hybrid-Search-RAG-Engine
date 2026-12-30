"""Final BM25 results on the ESCI test split, with 95% confidence intervals.

Compares milestone 1's untuned BM25 (all text fields, no stemming, k1 = 1.2, b = 0.75) with
the package defaults, which tune_bm25.py chose on train queries. Builds both indexes if they
are missing. Writes benchmarks/results/bm25_test.json.
"""

import argparse
import json
from pathlib import Path

from hybridsearch import esci
from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import evaluate, load_queries, worker_pool
from hybridsearch.product_search import IndexConfig, QueryConfig, build_product_index

RESULTS = Path(__file__).parent / "results"
RERANKING = (
    ("nDCG, full list", "random_ndcg", "rerank_ndcg"),
    ("nDCG@10", "random_ndcg@10", "rerank_ndcg@10"),
    (
        "nDCG, full list, published gains",
        "random_ndcg_published_gains",
        "rerank_ndcg_published_gains",
    ),
)
RETRIEVAL = ("retrieval_ndcg@10", "recall@10", "recall@100", "recall@1000", "judged@10")


def show(ci: list[float]) -> str:
    return f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/tuning"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    systems = {
        "untuned": (
            args.work_dir / "+description",
            IndexConfig(fields=esci.TEXT_FIELDS, stem=False),
            QueryConfig(k1=1.2, b=0.75, drop_stop_words=False),
        ),
        "tuned": (args.work_dir / "title+brand+color-stem", IndexConfig(), QueryConfig()),
    }
    for index_dir, index_config, _ in systems.values():
        if not (index_dir / "stats.json").exists():
            build_product_index(args.raw_dir, index_dir, index_config)

    external_ids = json.loads((systems["tuned"][0] / "external_ids.json").read_text())
    queries = load_queries(args.raw_dir, "test", external_ids)
    with worker_pool(args.workers) as pool:
        metrics = {
            name: evaluate(pool, index_dir, index_config.stem, [query_config], queries)[0]
            for name, (index_dir, index_config, query_config) in systems.items()
        }
    untuned, tuned = metrics["untuned"], metrics["tuned"]

    def ci(values) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(values)]

    result = {
        "test_queries": len(queries),
        "untuned": {name: ci(values) for name, values in untuned.items()},
        "tuned": {name: ci(values) for name, values in tuned.items()},
        "tuned_minus_untuned": {name: ci(tuned[name] - untuned[name]) for name in tuned},
    }
    (RESULTS / "bm25_test.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"{len(queries)} test queries\n")
    print("| Re-ranking the labelled products | Random | BM25 untuned | BM25 tuned |")
    print("|---|---|---|---|")
    for title, floor, name in RERANKING:
        cells = (result["tuned"][floor], result["untuned"][name], result["tuned"][name])
        print(f"| {title} | " + " | ".join(map(show, cells)) + " |")
    print("\n| Searching all products | BM25 untuned | BM25 tuned | Difference |")
    print("|---|---|---|---|")
    for name in RETRIEVAL:
        cells = (result[system][name] for system in ("untuned", "tuned", "tuned_minus_untuned"))
        print(f"| {name} | " + " | ".join(map(show, cells)) + " |")


if __name__ == "__main__":
    main()
