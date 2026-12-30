"""Choose how to fuse and re-rank, on the 2,000 dev queries. The test split is never read.

  1. Fusion: which BM25 index, by rank or by score, and how much weight BM25 gets. Searched
     together, because the best index alone need not be the best partner.
  2. Re-ranker: does training on ESCI help, and would more of it help? Measured by ordering
     the labelled products, which needs few pairs.
  3. How many fused results to re-order, and how much to trust the re-ranker over fusion.

Settings are ranked by retrieval nDCG@10. Needs `hybridsearch embed`, `hybridsearch build-hnsw`,
tune_bm25.py and train_reranker.py first. Writes benchmarks/results/hybrid_tuning.json.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
from hybrid_common import (
    BM25_INDEXES,
    DEPTH,
    arguments,
    fuse,
    load_split,
    product_texts,
    score_candidates,
    search_bm25,
    search_vectors,
)

from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import measure
from hybridsearch.fusion import rerank_top

OUTPUT = Path(__file__).parent / "results/hybrid_tuning.json"
SHOWN = ("retrieval_ndcg@10", "condensed_ndcg@10", "recall@100", "judged@10")
WEIGHTS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # BM25's share; vector search gets the rest
CS = (0, 1, 2, 5, 20, 60)
RERANK_DEPTHS = (10, 20, 50, 100)
RERANK_WEIGHTS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def main() -> None:
    args = arguments(__doc__).parse_args()
    queries, query_vectors = load_split(args, "dev")
    lexical = {index: search_bm25(index, queries) for index in BM25_INDEXES}
    semantic = search_vectors(args, query_vectors)

    def evaluate(label: dict, rankings: list[list[int]]) -> tuple[dict, np.ndarray]:
        # Cut every ranking to the same length: a longer list has more labelled products for
        # condensed nDCG to count.
        rows = [
            measure(q, np.zeros(len(q.labels)), r[:DEPTH])
            for q, r in zip(queries, rankings, strict=True)
        ]
        means = {name: round(float(np.nanmean([r[name] for r in rows])), 4) for name in SHOWN}
        print(json.dumps(label | means), flush=True)
        return label | means, np.array([r["retrieval_ndcg@10"] for r in rows])

    def ids(lists):
        return [[h.doc_id for h in hits] for hits in lists]

    def compare(values: list[np.ndarray], first: int, second: int) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(values[first] - values[second])]

    singles = {f"bm25 {index}": lists for index, lists in lexical.items()} | {"vector": semantic}
    result = {
        "dev_queries": len(queries),
        "single": [evaluate({"system": n}, ids(lists))[0] for n, lists in singles.items()],
    }

    settings = [
        {"index": i, "method": "rank", "weight": w, "c": c}
        for i, w, c in product(BM25_INDEXES, WEIGHTS, CS)
    ] + [{"index": i, "method": "score", "weight": w} for i, w in product(BM25_INDEXES, WEIGHTS)]

    def fused_with(index: str, **how):
        return fuse(lexical[index], semantic, **how)

    rows, values = zip(*(evaluate(s, ids(fused_with(**s))) for s in settings), strict=True)
    order = np.argsort([-v.mean() for v in values])
    best = settings[order[0]]
    other = {
        "rank_fusion": next(i for i in order if settings[i]["method"] == "rank"),
        "short_index": next(i for i in order if settings[i]["index"] == "short"),
    }
    result |= {"fusion": rows, "best_fusion": best}
    result["best_fusion_minus_best_with"] = {
        name: compare(values, order[0], i) for name, i in other.items()
    }
    print(json.dumps([best, result["best_fusion_minus_best_with"]]), flush=True)

    fused = fused_with(**best)
    labelled = [set(q.labels) for q in queries]
    shortlists = [{h.doc_id for h in hits[: RERANK_DEPTHS[-1]]} for hits in fused]
    texts = product_texts(args.raw_dir, set().union(*labelled, *shortlists))

    result["training"] = []
    for name, model in (
        ("before training", "base"),
        ("25% of a pass", "checkpoint-0.25"),
        ("50% of a pass", "checkpoint-0.5"),
        ("one full pass", "final"),
    ):
        scores = score_candidates(args, model, "dev", queries, labelled, texts)
        rows = [
            measure(q, np.array([s[d] for d in sorted(q.labels)]), [])
            for q, s in zip(queries, scores, strict=True)
        ]
        row = {"model": name} | {
            m: round(float(np.mean([r[m] for r in rows])), 4)
            for m in ("rerank_ndcg", "rerank_ndcg@10")
        }
        result["training"].append(row)
        print(json.dumps(row), flush=True)

    scores = score_candidates(args, "final", "dev", queries, shortlists, texts)
    grid = [{"depth": d, "weight": w} for d, w in product(RERANK_DEPTHS, RERANK_WEIGHTS)]
    rows, reranked = zip(
        *(
            evaluate(g, [rerank_top(h, s, **g) for h, s in zip(fused, scores, strict=True)])
            for g in grid
        ),
        strict=True,
    )
    # Cost grows with depth, so take the smallest depth that is not measurably worse than the
    # best: the 95% interval of the loss must reach zero.
    highest = int(np.argmax([v.mean() for v in reranked]))
    for depth in RERANK_DEPTHS:
        top = max(
            (i for i, g in enumerate(grid) if g["depth"] == depth), key=lambda i: reranked[i].mean()
        )
        loss = compare(reranked, highest, top)
        if loss[1] <= 0:
            break
    pure = max(
        (i for i, g in enumerate(grid) if g["weight"] == 1), key=lambda i: reranked[i].mean()
    )
    result |= {"reranking": rows, "best_reranking": grid[top]}
    result["highest_scoring_reranking"] = grid[highest]
    result["best_reranking_loss_against_highest"] = loss
    result["best_reranking_minus_fusion_only"] = [
        round(v, 4) for v in mean_with_ci(reranked[top] - values[order[0]])
    ]
    result["best_reranking_minus_best_without_blending"] = compare(reranked, top, pure)
    print(json.dumps({k: v for k, v in result.items() if k.startswith("best")}, indent=2))
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
