"""Redraw every chart in the README from the saved results: `uv run python benchmarks/charts.py`

Takes seconds, because it measures nothing. Each benchmark's own script updates the numbers.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent / "results"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"


def new_chart(title: str, size: tuple[float, float]):
    plt.rcParams |= {"svg.hashsalt": "charts", "svg.fonttype": "none", "font.size": 12}
    figure, axis = plt.subplots(figsize=size, facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    axis.set_title(title, loc="left", color=INK, fontsize=14)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, which="both", length=0)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)
    return figure, axis


def save(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(RESULTS / name, metadata={"Date": None})
    plt.close(figure)


def hnsw_curve() -> None:
    result = json.loads((RESULTS / "hnsw_curve.json").read_text())
    figure, axis = new_chart(
        f"HNSW on {result['products']:,} products: recall against speed", (8, 5)
    )
    for key, label, color, marker in (
        ("ours", "This project (Numba)", BLUE, "o"),
        ("faiss", "FAISS (C++)", ORANGE, "s"),
    ):
        points = result[key]["curve"]
        x, y = [p["recall@10"] for p in points], [p["qps"] for p in points]
        axis.plot(x, y, color=color, marker=marker, markersize=8, linewidth=2, label=label)
    axis.set_yscale("log")
    ticks = [250, 500, 1000, 2000, 4000, 8000]
    axis.set_yticks(ticks, [f"{t:,}" for t in ticks])
    axis.set_yticks([], minor=True)
    axis.set_xlabel("Recall@10 (share of the true 10 nearest found)", color=MUTED)
    axis.set_ylabel("Queries per second, one thread (log scale)", color=MUTED)
    axis.grid(True, which="major", color=GRID, linewidth=0.8)
    axis.legend(frameon=False, labelcolor=INK)
    save(figure, "hnsw_curve.svg")


def ablation() -> None:
    systems = json.loads((RESULTS / "hybrid_test.json").read_text())["systems"]
    names = (
        ("vectors", "Vectors"),
        ("BM25", "BM25"),
        ("vectors + re-ranker", "Vectors + re-ranker"),
        ("BM25 + re-ranker", "BM25 + re-ranker"),
        ("fused", "BM25 + vectors"),
        ("fused + re-ranker", "BM25 + vectors + re-ranker"),
    )
    figure, axis = new_chart("What each component adds (ESCI test, 95% intervals)", (8, 4.2))
    for row, (key, _) in enumerate(names):
        mean, low, high = systems[key]["retrieval_ndcg@10"]
        axis.barh(row, mean, height=0.55, color=BLUE)
        axis.plot([low, high], [row, row], color=INK, linewidth=1.5)
        axis.text(high + 0.005, row, f"{mean:.3f}", va="center", color=INK)
    axis.set_yticks(range(len(names)), [label for _, label in names], color=INK)
    axis.set_xlim(0, 0.4)
    axis.set_xlabel("nDCG@10, searching all products", color=MUTED)
    axis.grid(True, axis="x", color=GRID, linewidth=0.8)
    save(figure, "ablation.svg")


def load_test() -> None:
    rows = json.loads((RESULTS / "load_test.json").read_text())["docker"]["by_rate"]
    figure, axis = new_chart("Search latency under load, in Docker", (8, 4.5))
    x = [r["requests_per_second"] for r in rows]
    for key, label, color, marker in (
        ("p99_ms", "p99", ORANGE, "s"),
        ("p50_ms", "p50", BLUE, "o"),
    ):
        y = [r[key] for r in rows]
        axis.plot(x, y, color=color, marker=marker, markersize=8, linewidth=2, label=label)
    axis.set_ylim(bottom=0)
    axis.set_xticks(x, [f"{r:g}" for r in x])
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axis.set_xlabel("Requests per second", color=MUTED)
    axis.set_ylabel("Milliseconds", color=MUTED)
    axis.grid(True, axis="y", color=GRID, linewidth=0.8)
    axis.legend(frameon=False, labelcolor=INK)
    save(figure, "load_test.svg")


def filing_retrieval() -> None:
    test = json.loads((RESULTS / "filing_retrieval.json").read_text())["financebench"]["test"]
    names = (
        ("fused, any filing", "Search all 358 filings"),
        ("fused, any year", "Only the company in the question"),
        ("fused", "Only that company and year"),
    )
    figure, axis = new_chart("Finding the right page (FinanceBench, 95% intervals)", (8, 2.9))
    for row, (key, _) in enumerate(reversed(names)):
        mean, low, high = test["systems"][key]["recall@5"]
        axis.barh(row, mean, height=0.55, color=BLUE)
        axis.plot([low, high], [row, row], color=INK, linewidth=1.5)
        axis.text(high + 0.01, row, f"{mean:.3f}", va="center", color=INK)
    axis.set_yticks(range(len(names)), [label for _, label in reversed(names)], color=INK)
    axis.set_xlim(0, 0.8)
    axis.set_xlabel("Recall@5, 50 questions about 15 companies", color=MUTED)
    axis.grid(True, axis="x", color=GRID, linewidth=0.8)
    save(figure, "filing_retrieval.svg")


if __name__ == "__main__":
    filing_retrieval()
    hnsw_curve()
    ablation()
    load_test()
