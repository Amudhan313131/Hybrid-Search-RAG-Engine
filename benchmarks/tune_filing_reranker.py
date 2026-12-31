"""Choose how to re-rank passages of filings, on the 883 dev questions of FinQA.

Compares the web-search model with the one trained on FinQA's train questions, and picks how
many chunks to re-rank and how much the re-ranker's score counts. FinanceBench is not read.
Writes benchmarks/results/filing_reranker_tuning.json.

Needs tune_filing_search.py, train_filing_reranker.py and scripts/make_filing_models.py.
"""

import json

import numpy as np
from filings_common import (
    FINQA,
    RESULTS,
    Reranker,
    finqa_search,
    pages_of,
    rows_of,
)

from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.fusion import rerank_top
from hybridsearch.rag.t2ragbench import load_questions

DEPTHS = (10, 20, 50)
WEIGHTS = (0.3, 0.5, 0.6, 0.7, 0.8, 1.0)
TOLERANCE = 0.005


def main() -> None:
    questions = load_questions(FINQA, "dev")
    search = finqa_search()
    joined = search.index.joined
    fused = [search.fuse(*search.candidates(q.text)) for q in questions]

    def score(rankings) -> list[dict]:
        return [
            measure(pages_of(joined, rows), q) for rows, q in zip(rankings, questions, strict=True)
        ]

    def means(measured) -> dict[str, float]:
        return {name: float(np.mean([m[name] for m in measured])) for name in measured[0]}

    without = score([rows_of(hits) for hits in fused])
    result = {"questions": len(questions), "no_reranker": means(without), "models": {}}
    for model in ("reranker-base", "reranker"):
        reranker = Reranker(model, joined)
        scores = [
            reranker.scores(q.text, hits[: max(DEPTHS)])
            for q, hits in zip(questions, fused, strict=True)
        ]
        grid = {
            (depth, weight): score(
                [rerank_top(h, s, depth, weight) for h, s in zip(fused, scores, strict=True)]
            )
            for depth in DEPTHS
            for weight in WEIGHTS
        }
        mrr = {key: means(measured)["mrr"] for key, measured in grid.items()}
        # Re-ranking is slow, so take the smallest depth that is about as good as the best.
        depth = min(d for d, w in grid if mrr[d, w] > max(mrr.values()) - TOLERANCE)
        weight = max(WEIGHTS, key=lambda w: mrr[depth, w])
        gain = [a["mrr"] - b["mrr"] for a, b in zip(grid[depth, weight], without, strict=True)]
        result["models"][model] = {
            "mrr": {f"depth {d}, weight {w}": value for (d, w), value in mrr.items()},
            "chosen": {"depth": depth, "weight": weight},
            "at_chosen": means(grid[depth, weight]),
            "mrr_gain_over_no_reranker": mean_with_ci(gain, questions),
        }
    RESULTS.joinpath("filing_reranker_tuning.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
