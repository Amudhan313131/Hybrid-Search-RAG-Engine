"""How often does the search find the right page of the right filing?

Runs the settings chosen on FinQA's dev questions, unchanged, on questions that were not used
to choose anything:

    financebench       150 questions over all 358 readable filings (the headline)
    financebench-84    the same questions over only the 84 filings they are about
    finqa-test         1,146 questions over 2,789 single pages

For each: every search on its own, fused, and with both re-rankers. On financebench-84 it also
varies how the filings are cut up. Those rows only show whether the choice made on FinQA
carries over. Nothing is chosen from them. Writes benchmarks/results/filing_retrieval.json.
"""

import argparse
import json
import time

import numpy as np
from filings_common import (
    FILINGS,
    FINQA,
    RESULTS,
    FilingSearch,
    pages_of,
    rows_of,
)

from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.fusion import rerank_top
from hybridsearch.rag import financebench, t2ragbench

CUTS = ((64, True), (128, True), (256, True), (512, True), (128, False))
BEST = "fused + trained re-ranker"
OUTPUT = RESULTS / "filing_retrieval.json"


def evaluate(search: FilingSearch, questions: list, rerank: bool) -> dict:
    rankings: dict[str, list] = {}
    seconds: dict[str, list[float]] = {}

    def timed(name, action, *args):
        start = time.perf_counter()
        result = action(*args)
        seconds.setdefault(name, []).append(time.perf_counter() - start)
        return result

    chosen = {}
    if rerank:
        tuning = json.loads((RESULTS / "filing_reranker_tuning.json").read_text())
        chosen = {name: model["chosen"] for name, model in tuning["models"].items()}
    search.fused(questions[0].text)  # warm up
    for question in questions:
        by_words = timed("bm25", search.bm25, question.text)
        by_vector = timed("vectors", search.vectors, question.text)
        fused = search.fuse(by_words, by_vector)
        found = {
            "BM25": rows_of(by_words),
            "vectors": rows_of(by_vector),
            "fused": rows_of(fused),
        }
        for model, settings in chosen.items():
            depth, weight = settings["depth"], settings["weight"]
            scores = timed(model, search.rerank_scores, model, question.text, fused[:depth])
            label = "trained" if model == "reranker" else "web-search"
            found[f"fused + {label} re-ranker"] = rerank_top(fused, scores, depth, weight)
        for name, rows in found.items():
            rankings.setdefault(name, []).append(pages_of(search.joined, rows))

    measured = {
        name: [measure(pages, q) for pages, q in zip(ranked, questions, strict=True)]
        for name, ranked in rankings.items()
    }
    best = measured[BEST if rerank else "fused"]
    systems = {}
    for name, per_question in measured.items():
        systems[name] = {
            metric: mean_with_ci([m[metric] for m in per_question], questions)
            for metric in per_question[0]
        }
        systems[name]["best_system_gain_in_recall@5"] = mean_with_ci(
            [b["recall@5"] - m["recall@5"] for b, m in zip(best, per_question, strict=True)],
            questions,
        )
        # Finding the filing is a different problem from finding the page inside it.
        systems[name]["right_filing_first"] = float(
            np.mean(
                [
                    bool(r) and r[0][0] == q.doc_id
                    for r, q in zip(rankings[name], questions, strict=True)
                ]
            )
        )
    return {
        "questions": len(questions),
        "filings": len(search.index.segments),
        "chunks": len(search.joined.chunks),
        "systems": systems,
        "median_ms": {name: 1000 * float(np.median(times)) for name, times in seconds.items()},
        "recall@5_per_question": {
            q.question_id: m["recall@5"] for q, m in zip(questions, best, strict=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("financebench", "financebench-84", "finqa-test"))
    args = parser.parse_args()
    runs = {
        "financebench": (FILINGS / "all-pdfs", financebench.load_questions(FILINGS)),
        "financebench-84": (FILINGS / "pdfs", financebench.load_questions(FILINGS)),
        "finqa-test": (FINQA / "pdfs", t2ragbench.load_questions(FINQA, "test")),
    }
    result = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    for name, (pdfs, questions) in runs.items():
        if args.only not in (None, name):
            continue
        result[name] = evaluate(FilingSearch(pdfs), questions, rerank=True)
        if name == "financebench-84":
            result["cutting on financebench-84"] = {
                f"{size} tokens{'' if titled else ', no title'}": evaluate(
                    FilingSearch(pdfs, size, titled), questions, rerank=False
                )["systems"]
                for size, titled in CUTS
            }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        for system, scores in result[name]["systems"].items():
            shown = {m: [round(x, 3) for x in scores[m]] for m in ("recall@5", "recall@10", "mrr")}
            print(f"{name:16} {system:32} {shown}", flush=True)


if __name__ == "__main__":
    main()
