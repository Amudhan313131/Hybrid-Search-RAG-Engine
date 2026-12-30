"""Compare small pretrained encoders on 500 dev queries, by re-ranking the labelled products.

Re-ranking needs only about 10,000 products encoded per model, not all 1.2 million, so it is
a cheap stand-in for full retrieval. Writes benchmarks/results/encoders.json.
"""

import json
import time
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.encoder import Encoder, EncoderConfig
from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import dev_queries, load_queries, measure
from hybridsearch.product_search import IndexConfig, ProductSearch, QueryConfig

METRIC = "rerank_ndcg@10"
OUTPUT = Path(__file__).parent / "results/encoders.json"
CHOSEN = EncoderConfig()
CANDIDATES = (
    CHOSEN,
    EncoderConfig(
        "intfloat/e5-small-v2",
        "ffb93f3bd4047442299a41ebb6fa998a38507c52",
        pooling="mean",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
    EncoderConfig(
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        "b207367332321f8e44f96e224ef15bc607f4dbf0",
        pooling="mean",
        query_prefix="",
    ),
    EncoderConfig(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        pooling="mean",
        query_prefix="",
    ),
)


def main() -> None:
    raw_dir = Path("data/raw")
    bm25 = ProductSearch.load(Path("artifacts/bm25"), QueryConfig())
    queries = dev_queries(load_queries(raw_dir, "train", bm25.index.external_ids))[:500]
    needed = sorted({doc for q in queries for doc in q.labels})
    row_of = {doc: row for row, doc in enumerate(needed)}
    products = esci.iter_products(raw_dir / esci.PRODUCTS, fields=IndexConfig().fields)
    texts = [p.text for doc, p in enumerate(products) if doc in row_of]

    scores = {
        "BM25": [measure(q, bm25.scores(q.text)[sorted(q.labels)], [])[METRIC] for q in queries]
    }
    speed = {}
    for config in CANDIDATES:
        encoder = Encoder(config)
        start = time.perf_counter()
        passages = encoder.encode_passages(texts)
        speed[config.model] = round(len(texts) / (time.perf_counter() - start))
        query_vectors = encoder.encode_queries([q.text for q in queries])
        scores[config.model] = [
            measure(q, passages[[row_of[d] for d in sorted(q.labels)]] @ v, [])[METRIC]
            for q, v in zip(queries, query_vectors, strict=True)
        ]

    best = np.array(scores[CHOSEN.model])
    rows = {
        name: {
            METRIC: [round(v, 4) for v in mean_with_ci(values)],
            "chosen_minus_this": [round(v, 4) for v in mean_with_ci(best - np.array(values))],
            "products_per_second_fp32": speed.get(name),
        }
        for name, values in scores.items()
    }
    result = {"queries": len(queries), "products": len(texts), "chosen": CHOSEN.model}
    OUTPUT.write_text(json.dumps(result | {"systems": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
