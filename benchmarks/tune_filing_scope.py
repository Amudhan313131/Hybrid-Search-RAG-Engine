"""Choose how to find the right filing, on 100 questions of FinanceBench.

Settings from FinQA did badly on FinanceBench, whose questions do not quote the filing. After
reading why, the companies were split: the ones whose questions were read are dev questions,
used here. The other 50 questions are only scored by filing_retrieval.py.

Adds one part at a time, then picks how much vectors count and how to re-rank.
Writes benchmarks/results/filing_scope_tuning.json.
"""

import json

import numpy as np
from filings_common import (
    FILINGS,
    RESULTS,
    Reranker,
    open_index,
    pages_of,
    rows_of,
    split_of,
)

from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.fusion import fuse_scores, rerank_top
from hybridsearch.rag.financebench import load_filings, load_questions
from hybridsearch.rag.search import FilingSearch, Scope

VECTOR_WEIGHTS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
DEPTHS = (20, 50)
RERANK_WEIGHTS = (0.3, 0.5, 0.7)


def main() -> None:
    filings = load_filings(FILINGS)
    questions = [q for q in load_questions(FILINGS) if split_of(q, filings) == "dev"]
    index = open_index(FILINGS / "all-pdfs")
    joined = index.joined

    def score(rankings) -> list[dict]:
        return [
            measure(pages_of(joined, rows), q) for rows, q in zip(rankings, questions, strict=True)
        ]

    def means(measured) -> dict[str, float]:
        return {name: float(np.mean([m[name] for m in measured])) for name in measured[0]}

    scopes = {
        "every filing": None,
        "company": Scope(filings, use_year=False),
        "company and year": Scope(filings),
    }
    result = {"questions": len(questions), "scopes": {}}
    for name, scope in scopes.items():
        search = FilingSearch(index, scope)
        candidates = [search.candidates(q.text) for q in questions]
        by_weight = {
            w: [fuse_scores(pair, (1 - w, w)) for pair in candidates] for w in VECTOR_WEIGHTS
        }
        result["scopes"][name] = {
            f"vectors {w}": means(score(map(rows_of, fused))) for w, fused in by_weight.items()
        }
    result["right_filings_in_scope"] = sum(
        (scope := scopes["company and year"].documents(q.text)) is None or q.doc_id in scope
        for q in questions
    )
    mrr = {w: result["scopes"]["company and year"][f"vectors {w}"]["mrr"] for w in VECTOR_WEIGHTS}
    weight = max(mrr, key=mrr.get)
    fused, without = by_weight[weight], score(map(rows_of, by_weight[weight]))
    result["chosen_vector_weight"] = weight

    result["rerankers"] = {}
    for model in ("reranker-base", "reranker"):
        reranker = Reranker(model, joined)
        scores = [
            reranker.scores(q.text, hits[: max(DEPTHS)])
            for q, hits in zip(questions, fused, strict=True)
        ]
        grid = {
            (d, w): score([rerank_top(h, s, d, w) for h, s in zip(fused, scores, strict=True)])
            for d in DEPTHS
            for w in RERANK_WEIGHTS
        }
        best = max(grid, key=lambda key: means(grid[key])["mrr"])
        result["rerankers"][model] = {
            "grid": {f"depth {d}, weight {w}": means(m) for (d, w), m in grid.items()},
            "chosen": {"depth": best[0], "weight": best[1]},
            "gain_over_no_reranker": {
                metric: mean_with_ci(
                    [a[metric] - b[metric] for a, b in zip(grid[best], without, strict=True)],
                    questions,
                )
                for metric in ("recall@5", "mrr")
            },
        }
    RESULTS.joinpath("filing_scope_tuning.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
