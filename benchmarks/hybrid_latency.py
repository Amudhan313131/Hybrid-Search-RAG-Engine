"""Time each step of hybrid search, one query at a time, on 500 dev queries.

Uses the settings in hybrid_tuning.json. Run it with nothing else on the machine. Pass --bf16
on CPUs with AMX or AVX512-BF16. Writes benchmarks/results/hybrid_latency_{bf16,fp32}.json.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
from hybrid_common import BM25_INDEXES, DEPTH, arguments, fuse, load_split

from hybridsearch import esci
from hybridsearch.encoder import Encoder, EncoderConfig
from hybridsearch.fusion import rerank_top
from hybridsearch.hnsw import HNSW
from hybridsearch.product_search import IndexConfig, ProductSearch
from hybridsearch.reranker import Reranker

RESULTS = Path(__file__).parent / "results"
QUERIES = 500
WARM_UP = 20


def main() -> None:
    args = arguments(__doc__).parse_args()
    tuning = json.loads((RESULTS / "hybrid_tuning.json").read_text())
    fusion, reranking = dict(tuning["best_fusion"]), tuning["best_reranking"]
    engine = ProductSearch.load(*BM25_INDEXES[fusion.pop("index")])
    hnsw = HNSW.load(args.hnsw_dir, np.load(args.vector_dir / "products.npy"))
    encoder = Encoder(EncoderConfig())
    reranker = Reranker(args.reranker_dir / "final", bf16=args.bf16)
    products = esci.iter_products(args.raw_dir / esci.PRODUCTS, fields=IndexConfig().fields)
    texts = [p.text for p in products]
    queries = [q.text for q in load_split(args, "dev")[0][:QUERIES]]

    # Without this, Python's garbage collector scans everything loaded above every 65 queries or
    # so, and each scan stalls one query for about 250 ms (bug diary 6).
    gc.collect()
    gc.freeze()

    steps = ("encode the query", "BM25", "HNSW", "fuse", "re-rank", "total")
    times = []
    for query in queries[:WARM_UP] + queries:
        clock = [time.perf_counter()]
        vector = encoder.encode_queries([query])[0]
        clock.append(time.perf_counter())
        lexical = engine.search(query, DEPTH)
        clock.append(time.perf_counter())
        semantic = hnsw.search(vector, DEPTH, ef=DEPTH)
        clock.append(time.perf_counter())
        [hits] = fuse([lexical], [semantic], **fusion)
        clock.append(time.perf_counter())
        top = [h.doc_id for h in hits[: reranking["depth"]]]
        scores = reranker.score(query, [texts[d] for d in top]).tolist()
        rerank_top(hits, dict(zip(top, scores, strict=True)), **reranking)
        clock.append(time.perf_counter())
        times.append([*np.diff(clock), clock[-1] - clock[0]])

    ms = np.array(times[WARM_UP:]) * 1000
    result = {"queries": len(ms), "precision": "bf16" if args.bf16 else "fp32"} | {
        step: {f"p{p}_ms": round(float(np.percentile(ms[:, i], p)), 1) for p in (50, 99)}
        for i, step in enumerate(steps)
    }
    print(json.dumps(result, indent=2))
    output = RESULTS / f"hybrid_latency_{result['precision']}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
