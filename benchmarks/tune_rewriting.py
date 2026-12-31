"""Does a language model find better search words than the question itself? Dev questions only.

After milestone 7, 45 of the 100 dev questions had the right filing in the top 5 but the wrong
page. See src/hybridsearch/rag/rewrite.py for the idea.

    uv run python benchmarks/tune_rewriting.py
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from answers import PARALLEL, REPLIES, RETRIES, load_split
from filings_common import RESULTS, pages_of, rows_of

from hybridsearch.bundle import FILINGS_MANIFEST, fetch
from hybridsearch.evaluation.batch import in_parallel
from hybridsearch.evaluation.cached_model import CachedModel
from hybridsearch.evaluation.pages import CUTOFFS, mean_with_ci, measure
from hybridsearch.fusion import fuse_ranks
from hybridsearch.rag.claude import ANSWER_MODEL, PRICES, Claude
from hybridsearch.rag.rewrite import search_with, write_searches
from hybridsearch.rag.service import open_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=PRICES, default=ANSWER_MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--budget", type=float, default=5, help="dollars, over all runs")
    parser.add_argument("--service-dir", type=Path, default=Path("artifacts/service"))
    parser.add_argument("--bundle-url", default=os.environ.get("HYBRIDSEARCH_BUNDLE_URL"))
    args = parser.parse_args()

    questions, _ = load_split("dev")
    folder = fetch(args.service_dir, args.bundle_url, manifest_file=FILINGS_MANIFEST)
    search = open_search(folder, PARALLEL)
    model = CachedModel(Claude(args.model, args.effort, RETRIES), REPLIES, args.budget)
    replies = in_parallel(lambda q: write_searches(model, q.text), questions)

    scores: dict[str, list[dict[str, float]]] = {"question": [], "searches": [], "both": []}
    for question, reply in zip(questions, replies, strict=True):
        original = search_with(search, question.text, [])
        joined = search_with(search, question.text, reply.data["searches"])
        for name, hits in [
            ("question", original),
            ("searches", joined),
            # The question counts as much as all the searches together.
            ("both", fuse_ranks([original, joined], [1.0, 1.0])),
        ]:
            scores[name].append(measure(pages_of(search.index.joined, rows_of(hits)), question))

    def compare(name: str, metric: str) -> dict[str, list[float]]:
        values = np.array([row[metric] for row in scores[name]])
        before = np.array([row[metric] for row in scores["question"]])
        return {
            "value": mean_with_ci(values, questions),
            "gain": mean_with_ci(values - before, questions),
        }

    result = {
        "rewriting_by": model.name,
        "cost_usd_per_question": float(np.mean([r.cost_usd for r in replies])),
        "seconds_p50": float(np.median([r.seconds for r in replies])),
        "scores": {
            name: {f"recall@{k}": compare(name, f"recall@{k}") for k in CUTOFFS} for name in scores
        },
    }
    (RESULTS / "filing_rewriting.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, metrics in result["scores"].items():
        print(f"{name:9}", {k: [round(x, 3) for x in v["value"]] for k, v in metrics.items()})


if __name__ == "__main__":
    main()
