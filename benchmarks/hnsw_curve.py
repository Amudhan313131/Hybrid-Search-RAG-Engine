"""Recall against speed for our HNSW, FAISS's HNSW and exact search, on all products.

All three search the same vectors with the same 2,000 dev queries, one query at a time on one
thread. Both HNSW indexes use the same m and ef_construction and are built on one thread.
Recall@10 is the share of the true 10 nearest products that a search returns.

Needs `hybridsearch embed` first. Writes benchmarks/results/hnsw_curve.json and .svg, and
saves our index for later use.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # must be set before numpy and faiss load

import faiss  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hybridsearch.encoder import Encoder, EncoderConfig, embed_queries  # noqa: E402
from hybridsearch.evaluation.product_queries import dev_queries, load_queries  # noqa: E402
from hybridsearch.hnsw import HNSW, exact_search  # noqa: E402

RESULTS = Path(__file__).parent / "results"
EFS = (10, 20, 40, 80, 160, 320, 640)
K = 10


def timed(search, queries: np.ndarray) -> tuple[np.ndarray, dict]:
    """Run each query alone and return the ids found with speed figures."""
    for query in queries[:100]:  # warm caches, and compile our code
        search(query)
    found, times = [], []
    for query in queries:
        start = time.perf_counter()
        found.append(search(query))
        times.append(time.perf_counter() - start)
    p50, p99 = np.percentile(times, [50, 99]) * 1000
    speed = {"qps": 1 / np.mean(times), "p50_ms": p50, "p99_ms": p99}
    return np.array(found), {name: round(float(v), 3) for name, v in speed.items()}


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    hits = [len(set(f) & set(t)) for f, t in zip(found.tolist(), truth.tolist(), strict=True)]
    return round(float(np.mean(hits)) / K, 4)


def draw(result: dict, path: Path) -> None:
    ink, muted, surface = "#191919", "#666666", "#ffffff"
    plt.rcParams |= {"svg.hashsalt": "hnsw", "svg.fonttype": "none", "font.size": 12}
    figure, axis = plt.subplots(figsize=(8, 5), facecolor=surface)
    axis.set_facecolor(surface)
    for key, label, color, marker in (
        ("ours", "This project (Numba)", "#257de0", "o"),
        ("faiss", "FAISS (C++)", "#f47230", "s"),
    ):
        points = result[key]["curve"]
        x, y = [p["recall@10"] for p in points], [p["qps"] for p in points]
        axis.plot(x, y, color=color, marker=marker, markersize=8, linewidth=2, label=label)
    axis.set_yscale("log")
    ticks = [250, 500, 1000, 2000, 4000, 8000]
    axis.set_yticks(ticks, [f"{t:,}" for t in ticks])
    axis.set_yticks([], minor=True)
    axis.set_xlabel("Recall@10 (share of the true 10 nearest found)", color=muted)
    axis.set_ylabel("Queries per second, one thread (log scale)", color=muted)
    axis.set_title(
        f"HNSW on {result['products']:,} products: recall against speed",
        loc="left",
        color=ink,
        fontsize=14,
    )
    axis.grid(True, which="major", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=muted, which="both")
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, labelcolor=ink)
    figure.tight_layout()
    figure.savefig(path, metadata={"Date": None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/bm25"))
    parser.add_argument("--vector-dir", type=Path, default=Path("artifacts/vectors"))
    parser.add_argument("--hnsw-dir", type=Path, default=Path("artifacts/hnsw"))
    parser.add_argument("--redraw", action="store_true", help="only redraw the chart")
    args = parser.parse_args()
    output = RESULTS / "hnsw_curve.json"
    if args.redraw:
        draw(json.loads(output.read_text()), RESULTS / "hnsw_curve.svg")
        return

    external_ids = json.loads((args.index_dir / "external_ids.json").read_text())
    dev = dev_queries(load_queries(args.raw_dir, "train", external_ids))
    queries = embed_queries(
        [q.text for q in dev], args.vector_dir / "dev.npz", Encoder(EncoderConfig())
    )
    vectors = np.load(args.vector_dir / "products.npy")
    result = {"products": len(vectors), "queries": len(queries), "machine": platform.processor()}

    truth, speed = timed(lambda q: exact_search(vectors, q[None], K)[0], queries[:200])
    result["exact"] = speed
    truth = exact_search(vectors, queries, K)
    print("exact", speed, flush=True)

    HNSW.build(vectors[:100])  # compile outside the timed build
    start = time.perf_counter()
    ours = HNSW.build(vectors, progress=lambda n: print(f"ours: {n:,} inserted", flush=True))
    result["ours"] = {"build_seconds": round(time.perf_counter() - start, 1), "curve": []}
    result |= {"m": ours.m, "ef_construction": ours.ef_construction}
    ours.save(args.hnsw_dir)
    for ef in EFS:
        before = ours.distances_computed
        found, speed = timed(lambda q, ef=ef: [h.doc_id for h in ours.search(q, K, ef)], queries)
        computed = (ours.distances_computed - before) / (len(queries) + 100)
        row = {"ef": ef, "recall@10": recall_at_k(found, truth)} | speed
        result["ours"]["curve"].append(row | {"distances_per_query": round(computed)})
        print("ours", result["ours"]["curve"][-1], flush=True)
    links = ours.graph.links0.nbytes + ours.graph.upper_links.nbytes
    result["ours"]["link_megabytes"] = round(links / 1e6)

    faiss.omp_set_num_threads(1)
    reference = faiss.IndexHNSWFlat(vectors.shape[1], ours.m, faiss.METRIC_INNER_PRODUCT)
    reference.hnsw.efConstruction = ours.ef_construction
    start = time.perf_counter()
    reference.add(vectors)
    result["faiss"] = {"build_seconds": round(time.perf_counter() - start, 1), "curve": []}
    print("faiss built", result["faiss"], flush=True)
    for ef in EFS:
        reference.hnsw.efSearch = ef
        found, speed = timed(lambda q: reference.search(q[None], K)[1][0], queries)
        result["faiss"]["curve"].append({"ef": ef, "recall@10": recall_at_k(found, truth)} | speed)
        print("faiss", result["faiss"]["curve"][-1], flush=True)

    output.write_text(json.dumps(result, indent=2) + "\n")
    draw(result, RESULTS / "hnsw_curve.svg")


if __name__ == "__main__":
    main()
