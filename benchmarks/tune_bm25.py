"""Choose BM25's settings on 2,000 train queries. The test split is never read.

  1. Does stemming help? Compared for every set of text fields, at the default k1 and b.
  2. Which text fields, k1 and b? Searched together, because the best k1 depends on how
     long the documents are.
  3. Does dropping stop words from queries cost quality, and how much time does it save?

Settings are ranked by retrieval nDCG@10. Writes benchmarks/results/bm25_tuning.json.
Builds eight indexes on the first run and reuses them afterwards.
"""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.evaluation.metrics import mean_with_ci
from hybridsearch.evaluation.product_queries import dev_queries, evaluate, load_queries, worker_pool
from hybridsearch.product_search import IndexConfig, ProductSearch, QueryConfig, build_product_index

UNTUNED = QueryConfig(k1=1.2, b=0.75, drop_stop_words=False)  # Lucene's k1 and b
SELECT_BY = "retrieval_ndcg@10"
SHOWN = (SELECT_BY, "recall@100", "rerank_ndcg", "judged@10")
FIELD_SETS = {
    "title": esci.TEXT_FIELDS[:1],
    "title+brand+color": esci.TEXT_FIELDS[:3],
    "+bullets": esci.TEXT_FIELDS[:4],
    "+description": esci.TEXT_FIELDS,
}
K1S = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2)
BS = (0.25, 0.5, 0.75, 1.0)
OUTPUT = Path(__file__).parent / "results/bm25_tuning.json"


def summarise(label: dict, metrics: dict) -> dict:
    row = label | {name: round(float(metrics[name].mean()), 4) for name in SHOWN}
    print(json.dumps(row), flush=True)
    return row


def latency_ms(index_dir: Path, config: QueryConfig, texts: list[str]) -> dict[str, float]:
    """Time single queries in this process: scoring and top 10, no server."""
    engine = ProductSearch.load(index_dir, config)
    engine.search(texts[0])
    times = []
    for text in texts:
        start = time.perf_counter()
        engine.search(text)
        times.append((time.perf_counter() - start) * 1000)
    return {f"p{q}_ms": round(float(np.percentile(times, q)), 1) for q in (50, 99)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/tuning"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--builders", type=int, default=2, help="each needs up to 6 GB of memory")
    args = parser.parse_args()

    indexes = {
        (name, stem): (args.work_dir / f"{name}{'-stem' if stem else ''}", IndexConfig(f, stem))
        for (name, f), stem in product(FIELD_SETS.items(), (False, True))
    }
    with worker_pool(args.builders) as pool:
        missing = [(d, c) for d, c in indexes.values() if not (d / "stats.json").exists()]
        # Largest first, so the slow builds overlap.
        builds = [pool.submit(build_product_index, args.raw_dir, d, c) for d, c in missing[::-1]]
        for build in builds:
            build.result()

    # Every index holds the same products in the same order, so doc ids agree.
    first_dir = next(iter(indexes.values()))[0]
    external_ids = json.loads((first_dir / "external_ids.json").read_text())
    dev = dev_queries(load_queries(args.raw_dir, "train", external_ids))

    with worker_pool(args.workers) as pool:
        stem_rows = []
        for (name, stem), (index_dir, _) in indexes.items():
            [metrics] = evaluate(pool, index_dir, stem, [UNTUNED], dev)
            size = json.loads((index_dir / "stats.json").read_text())["bytes_on_disk"]
            label = {"fields": name, "stem": stem, "megabytes": size // 10**6}
            stem_rows.append(summarise(label, metrics))
        plain, stemmed = (
            [row[SELECT_BY] for row in stem_rows if row["stem"] == stem] for stem in (False, True)
        )
        if not all(s > p for p, s in zip(plain, stemmed, strict=True)):
            raise RuntimeError("stemming no longer helps everywhere: add it to the joint search")

        grid = [QueryConfig(k1, b, drop_stop_words=False) for k1, b in product(K1S, BS)]
        grid_rows, per_query = [], {}
        for name in FIELD_SETS:
            for config, metrics in zip(
                grid, evaluate(pool, indexes[name, True][0], True, grid, dev), strict=True
            ):
                label = {"fields": name, "k1": config.k1, "b": config.b}
                grid_rows.append(summarise(label, metrics))
                per_query[name, config] = metrics[SELECT_BY]
        name, config = max(per_query, key=lambda key: per_query[key].mean())

        best_dir = indexes[name, True][0]
        no_stops = replace(config, drop_stop_words=True)
        [stop_metrics] = evaluate(pool, best_dir, True, [no_stops], dev)
        summarise({"drop_stop_words": True}, stop_metrics)

    texts = [q.text for q in dev[:500]]
    result = {
        "dev_queries": len(dev),
        "selected_by": SELECT_BY,
        "stemming": stem_rows,
        "grid": grid_rows,
        "best": {"fields": name, "stem": True, "k1": config.k1, "b": config.b},
        "stop_words": {
            "gain_from_dropping_with_95_ci": [
                round(v, 4) for v in mean_with_ci(stop_metrics[SELECT_BY] - per_query[name, config])
            ],
            "latency_keeping": latency_ms(best_dir, config, texts),
            "latency_dropping": latency_ms(best_dir, no_stops, texts),
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": result["best"], "stop_words": result["stop_words"]}, indent=2))


if __name__ == "__main__":
    main()
