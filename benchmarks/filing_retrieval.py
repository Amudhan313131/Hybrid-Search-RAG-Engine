"""How often does the search find the right page of the right filing?

    financebench-test  50 questions about 15 companies, over all 358 readable filings
    financebench-dev   100 questions about the 17 companies used in tune_filing_scope.py
    finqa-test         1,146 questions over 2,789 single pages, with no filter by filing

The first is the headline, because nothing was chosen from those questions. They were part of
the first run (results/filing_retrieval_first_run.json), which is why this version exists.

Also removes one part of the search at a time, and cuts the filings up differently. Cutting is
compared on the 84 filings that the questions are about, because it needs an index per setting.
Writes benchmarks/results/filing_retrieval.json.
"""

import argparse
import json
import time

import numpy as np
from filings_common import (
    FILINGS,
    FINQA,
    RESULTS,
    Reranker,
    open_index,
    pages_of,
    rows_of,
    split_of,
)

from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.fusion import rerank_top
from hybridsearch.rag import financebench, t2ragbench
from hybridsearch.rag.search import FilingSearch, Scope

CUTS = ((128, True), (256, True), (512, True), (128, False))
SHIPPED = "fused"
RERANKERS = {"web-search": "reranker-base", "trained": "reranker"}
OUTPUT = RESULTS / "filing_retrieval.json"


class Run:
    """Ranked pages for every question and system."""

    def __init__(self, questions: list):
        self.questions = questions
        self.pages: dict[str, list] = {}
        self.seconds: dict[str, list[float]] = {}

    def timed(self, name, action, *args):
        start = time.perf_counter()
        result = action(*args)
        self.seconds.setdefault(name, []).append(time.perf_counter() - start)
        return result

    def systems(self, chosen=lambda question: True) -> dict:
        picked = [i for i, q in enumerate(self.questions) if chosen(q)]
        questions = [self.questions[i] for i in picked]
        measured = {
            name: [measure(ranked[i], self.questions[i]) for i in picked]
            for name, ranked in self.pages.items()
        }
        result = {"questions": len(questions), "systems": {}}
        for name, per_question in measured.items():
            against = measured.get(SHIPPED, per_question)
            result["systems"][name] = {
                metric: mean_with_ci([m[metric] for m in per_question], questions)
                for metric in per_question[0]
            } | {
                # Finding the filing is a different problem from finding the page inside it.
                "right_filing_first": float(
                    np.mean([self._right_filing_first(name, i) for i in picked])
                ),
                "recall@5_minus_shipped": mean_with_ci(
                    [
                        m["recall@5"] - s["recall@5"]
                        for m, s in zip(per_question, against, strict=True)
                    ],
                    questions,
                ),
            }
        return result

    def _right_filing_first(self, name: str, i: int) -> bool:
        first = self.pages[name][i][:1]  # empty if nothing was found
        return [doc_id for doc_id, _ in first] == [self.questions[i].doc_id]


def search_everything(index, questions, scope=None) -> Run:
    tuning = json.loads((RESULTS / "filing_scope_tuning.json").read_text())["rerankers"]
    search, joined = FilingSearch(index, scope), index.joined
    rerankers = {label: Reranker(model, joined) for label, model in RERANKERS.items()}
    run = Run(questions)
    search.search(questions[0].text)  # warm up
    for question in questions:
        by_words, by_vector = run.timed("search", search.candidates, question.text)
        fused = search.fuse(by_words, by_vector)
        found = {"BM25": rows_of(by_words), "vectors": rows_of(by_vector), "fused": rows_of(fused)}
        for label, reranker in rerankers.items():
            depth, weight = tuning[RERANKERS[label]]["chosen"].values()
            scores = run.timed(f"{label} re-ranker", reranker.scores, question.text, fused[:depth])
            found[f"fused + {label} re-ranker"] = rerank_top(fused, scores, depth, weight)
        for name, rows in found.items():
            run.pages.setdefault(name, []).append(pages_of(joined, rows))
    return run


def add_variant(run: Run, name: str, index, scope) -> None:
    search = FilingSearch(index, scope)
    run.pages[name] = [
        pages_of(index.joined, rows_of(search.fuse(*search.candidates(q.text))))
        for q in run.questions
    ]


def financebench_results() -> dict:
    filings, questions = financebench.load_filings(FILINGS), financebench.load_questions(FILINGS)
    index = open_index(FILINGS / "all-pdfs")
    run = search_everything(index, questions, Scope(filings))
    add_variant(run, "fused, any year", index, Scope(filings, use_year=False))
    add_variant(run, "fused, any filing", index, None)

    cuts = Run(questions)
    for size, titled in CUTS:
        name = f"{size} tokens{'' if titled else ', no title'}"
        add_variant(cuts, name, open_index(FILINGS / "pdfs", size, titled), Scope(filings))
    cuts.pages = {SHIPPED: cuts.pages.pop("128 tokens"), **cuts.pages}

    result = {"filings": len(index.segments), "chunks": len(index.joined.chunks)}
    result["median_ms"] = {n: 1000 * float(np.median(t)) for n, t in run.seconds.items()}
    for split in ("test", "dev"):
        result[split] = run.systems(lambda q, split=split: split_of(q, filings) == split)
        result[f"{split}, cutting, on 84 filings"] = cuts.systems(
            lambda q, split=split: split_of(q, filings) == split
        )
    result["recall@5_per_question"] = {
        q.question_id: measure(pages, q)["recall@5"]
        for q, pages in zip(questions, run.pages[SHIPPED], strict=True)
    }
    return result


def finqa_results() -> dict:
    index = open_index(FINQA / "pdfs")
    run = search_everything(index, t2ragbench.load_questions(FINQA, "test"))
    return {"pages": len(index.segments), "chunks": len(index.joined.chunks)} | run.systems()


def main() -> None:
    runs = {"financebench": financebench_results, "finqa-test": finqa_results}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=runs)
    args = parser.parse_args()
    result = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    for name in [args.only] if args.only else runs:
        result[name] = runs[name]()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
