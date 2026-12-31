"""Choose the settings for searching filings, on the 883 dev questions of FinQA.

FinanceBench is never read here. The score is MRR (1 / position of the right page, averaged),
because recall@10 is already close to its limit on these questions. Settings are chosen one
after the other: how to cut the pages, then BM25's k1 and b, then how to fuse.
Writes benchmarks/results/filing_tuning.json. Re-ranking is tuned in tune_filing_reranker.py.
"""

import json

import numpy as np
from filings_common import (
    DEPTH,
    ENCODER,
    FINQA,
    RESULTS,
    make_encoder,
    open_index,
    pages_of,
    rows_of,
)

from hybridsearch.bm25 import BM25
from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.fusion import fuse_ranks, fuse_scores
from hybridsearch.rag.t2ragbench import load_questions
from hybridsearch.tokenize import tokenize

VARIANTS = ((64, True), (128, True), (256, True), (512, True), (128, False), (256, False))
K1 = (0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2.0)
B = (0.25, 0.5, 0.75, 1.0)
TOLERANCE = 0.005
VECTOR_WEIGHTS = tuple(round(0.1 * i, 1) for i in range(1, 10))


def main() -> None:
    questions = load_questions(FINQA, "dev")
    encoder = make_encoder(ENCODER)
    vectors = [encoder.encode_query(q.text) for q in questions]
    words = [tokenize(q.text, stem=True) for q in questions]

    def score(joined, rankings) -> dict:
        measured = [
            measure(pages_of(joined, rows_of(hits)), q)
            for hits, q in zip(rankings, questions, strict=True)
        ]
        means = {name: float(np.mean([m[name] for m in measured])) for name in measured[0]}
        return means | {"per_question": [m["mrr"] for m in measured]}

    def bm25_hits(index, k1, b):
        bm25 = BM25(index, k1, b)
        return [bm25.search(w, DEPTH) for w in words]

    variants = {}
    for chunk_tokens, with_title in VARIANTS:
        joined = open_index(FINQA / "pdfs", encoder, chunk_tokens, with_title).joined
        by_words = bm25_hits(joined.bm25.index, 1.2, 0.75)
        by_vector = [joined.nearest(v, DEPTH) for v in vectors]
        fused = [fuse_scores(pair, (0.5, 0.5)) for pair in zip(by_words, by_vector, strict=True)]
        variants[chunk_tokens, with_title] = {
            "joined": joined,
            "by_vector": by_vector,
            "bm25": score(joined, by_words),
            "vectors": score(joined, by_vector),
            "fused_half_and_half": score(joined, fused),
        }

    def fused_mrr(key) -> float:
        return variants[key]["fused_half_and_half"]["mrr"]

    # Small chunks cost memory and time, so take the largest that is about as good as the best.
    best = max(map(fused_mrr, variants))
    chosen = max(key for key in variants if fused_mrr(key) > best - TOLERANCE)
    joined, by_vector = variants[chosen]["joined"], variants[chosen]["by_vector"]

    grid = {(k1, b): score(joined, bm25_hits(joined.bm25.index, k1, b)) for k1 in K1 for b in B}
    k1, b = max(grid, key=lambda key: grid[key]["mrr"])
    by_words = bm25_hits(joined.bm25.index, k1, b)

    pairs = list(zip(by_words, by_vector, strict=True))
    fusion = {
        f"scores, vectors {w}": score(joined, [fuse_scores(p, (1 - w, w)) for p in pairs])
        for w in VECTOR_WEIGHTS
    } | {
        f"ranks, vectors {w}": score(joined, [fuse_ranks(p, (1 - w, w)) for p in pairs])
        for w in (0.3, 0.5, 0.7)
    }
    best_fusion = max(fusion, key=lambda name: fusion[name]["mrr"])

    def gain(system: dict, reference: dict) -> list[float]:
        differences = np.subtract(system["per_question"], reference["per_question"])
        return mean_with_ci(differences, questions)

    def shown(system: dict) -> dict:
        return {name: value for name, value in system.items() if name != "per_question"}

    result = {
        "questions": len(questions),
        "cutting": {
            f"{size} tokens{'' if titled else ', no title'}": {
                "chunks": len(v["joined"].chunks),
                **{name: shown(v[name]) for name in ("bm25", "vectors", "fused_half_and_half")},
                "fused_mrr_against_chosen": gain(
                    v["fused_half_and_half"], variants[chosen]["fused_half_and_half"]
                ),
            }
            for (size, titled), v in variants.items()
        },
        "bm25": {f"k1={k1} b={b}": shown(s)["mrr"] for (k1, b), s in grid.items()},
        "fusion": {name: shown(s) for name, s in fusion.items()},
        "fusion_mrr_gain_over_bm25": gain(fusion[best_fusion], grid[k1, b]),
        "chosen": {
            "chunk_tokens": chosen[0],
            "with_title": chosen[1],
            "k1": k1,
            "b": b,
            "fusion": best_fusion,
        },
    }
    RESULTS.joinpath("filing_tuning.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
