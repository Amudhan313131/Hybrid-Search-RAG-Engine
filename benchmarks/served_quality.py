"""Check that the service's own files give the quality the ablation measured.

The ablation ran PyTorch in bf16 with full-precision vectors. The service runs ONNX Runtime with
an 8-bit re-ranker and vectors that were stored as float16. This runs the packaged
HybridSearch over a whole split and compares it with the ablation's pipeline, query by query.
Writes benchmarks/results/served_quality_{split}.json. The choice was made on dev; the test
split only confirms the headline number.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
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

from hybridsearch.bundle import MANIFEST
from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import measure
from hybridsearch.fusion import rerank_top
from hybridsearch.hybrid import HybridSearch

RESULTS = Path(__file__).parent / "results"
SHOWN = ("retrieval_ndcg@10", "condensed_ndcg@10", "recall@10", "recall@100")


def main() -> None:
    parser = arguments(__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--service-dir", type=Path, default=Path("artifacts/service"))
    args = parser.parse_args()
    version = json.loads(MANIFEST.read_text())["version"]
    queries, vectors = load_split(args, args.split)

    engine = HybridSearch.load(args.service_dir / version, os.cpu_count())
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        served = list(pool.map(lambda q: engine.search_ids(q.text)[0], queries))

    tuning = json.loads((RESULTS / "hybrid_tuning.json").read_text())
    fusion, reranking = dict(tuning["best_fusion"]), tuning["best_reranking"]
    fused = fuse(search_bm25(fusion.pop("index"), queries), search_vectors(args, vectors), **fusion)
    shortlists = [{h.doc_id for h in hits[: reranking["depth"]]} for hits in fused]
    texts = product_texts(args.raw_dir, set().union(*shortlists))
    scores = score_candidates(args, "final", args.split, queries, shortlists, texts)
    evaluated = [rerank_top(h, s, **reranking) for h, s in zip(fused, scores, strict=True)]

    def columns(rankings) -> dict[str, np.ndarray]:
        rows = [
            measure(q, np.zeros(len(q.labels)), r[:1000])
            for q, r in zip(queries, rankings, strict=True)
        ]
        return {m: np.array([row[m] for row in rows]) for m in SHOWN}

    def ci(values) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(values)]

    ours, reference = columns(served), columns(evaluated)
    result = {
        "bundle": version,
        "queries": len(queries),
        "served": {m: ci(v) for m, v in ours.items()},
        "served_minus_evaluated": {m: ci(ours[m] - reference[m]) for m in SHOWN},
        "same_top_10": round(
            float(np.mean([a[:10] == b[:10] for a, b in zip(served, evaluated, strict=True)])), 4
        ),
    }
    print(json.dumps(result, indent=2))
    output = RESULTS / f"served_quality_{args.split}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
