"""The Part 1 ablation on the ESCI test split: what each component adds, with 95% intervals.

Every setting comes from hybrid_tuning.json, chosen on dev queries. Run tune_hybrid.py first.
Writes benchmarks/results/hybrid_test.json.
"""

import json
from pathlib import Path

import numpy as np
from hybrid_common import (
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

RESULTS = Path(__file__).parent / "results"
RETRIEVAL = ("retrieval_ndcg@10", "condensed_ndcg@10", "recall@10", "recall@100", "judged@10")
TASK_1 = ("rerank_ndcg", "rerank_ndcg@10", "rerank_ndcg_published_gains")
FULL = "fused + re-ranker"


def main() -> None:
    args = arguments(__doc__).parse_args()
    tuning = json.loads((RESULTS / "hybrid_tuning.json").read_text())
    fusion, reranking = dict(tuning["best_fusion"]), tuning["best_reranking"]
    index = fusion.pop("index")
    queries, query_vectors = load_split(args, "test")
    partner = search_bm25(index, queries)  # the BM25 index that works best inside the hybrid
    semantic = search_vectors(args, query_vectors)
    sources = {
        # On its own, BM25 is represented by the index that works best on its own.
        "BM25": partner if index == "short" else search_bm25("short", queries),
        "vectors": semantic,
        "fused": fuse(partner, semantic, **fusion),
    }

    depth = reranking["depth"]
    labelled = [set(q.labels) for q in queries]
    shortlists = {
        name: [{h.doc_id for h in hits[:depth]} for hits in lists]
        for name, lists in sources.items()
    }
    everything = [known.union(*s) for known, *s in zip(labelled, *shortlists.values(), strict=True)]
    fused_only = [a | b for a, b in zip(labelled, shortlists["fused"], strict=True)]
    texts = product_texts(args.raw_dir, set().union(*everything))
    trained = score_candidates(args, "final", "test", queries, everything, texts)
    untrained = score_candidates(args, "base", "test", queries, fused_only, texts)

    def reranked(lists, scores):
        return [rerank_top(h, s, **reranking) for h, s in zip(lists, scores, strict=True)]

    rankings = {
        name: [[h.doc_id for h in hits] for hits in lists] for name, lists in sources.items()
    }
    rankings |= {f"{name} + re-ranker": reranked(lists, trained) for name, lists in sources.items()}
    rankings["fused + untrained re-ranker"] = reranked(sources["fused"], untrained)

    def ci(values) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(values)]

    columns = {}
    for name, ranked in rankings.items():
        rows = [
            measure(q, np.zeros(len(q.labels)), r) for q, r in zip(queries, ranked, strict=True)
        ]
        columns[name] = {m: np.array([row[m] for row in rows]) for m in RETRIEVAL}
    task_1 = {}
    for name, scores in (("untrained", untrained), ("trained", trained)):
        rows = [
            measure(q, np.array([s[d] for d in sorted(q.labels)]), [])
            for q, s in zip(queries, scores, strict=True)
        ]
        task_1[name] = {m: ci([row[m] for row in rows]) for m in TASK_1}

    result = {
        "test_queries": len(queries),
        "fusion": tuning["best_fusion"],
        "reranking": reranking,
        "systems": {s: {m: ci(v) for m, v in c.items()} for s, c in columns.items()},
        "full_system_minus": {
            s: {m: ci(columns[FULL][m] - c[m]) for m in RETRIEVAL}
            for s, c in columns.items()
            if s != FULL
        },
        "fused_minus": {
            s: {m: ci(columns["fused"][m] - columns[s][m]) for m in RETRIEVAL}
            for s in ("BM25", "vectors")
        },
        "ordering_labelled_products": task_1,
    }
    (RESULTS / "hybrid_test.json").write_text(json.dumps(result, indent=2) + "\n")

    print("| System | " + " | ".join(RETRIEVAL) + " |\n" + "|---" * (len(RETRIEVAL) + 1) + "|")
    for system, metrics in result["systems"].items():
        cells = (f"{m:.3f} [{a:.3f}, {b:.3f}]" for m, a, b in metrics.values())
        print(f"| {system} | " + " | ".join(cells) + " |")
    print("\nFull system minus:")
    for system, metrics in result["full_system_minus"].items():
        print(
            f"  {system}: {metrics['retrieval_ndcg@10']}, condensed {metrics['condensed_ndcg@10']}"
        )
    print("\nOrdering the labelled products:", json.dumps(task_1, indent=2))


if __name__ == "__main__":
    main()
