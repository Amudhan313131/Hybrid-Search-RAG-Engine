"""Ask every question of a split, and grade the answers. Costs money: see --estimate.

    uv run python benchmarks/answers.py dev --estimate          # free: tokens and dollars
    uv run python benchmarks/answers.py dev --pages 10          # one configuration
    uv run python benchmarks/answers.py dev --rewrite           # let the model write the searches
    uv run python benchmarks/answers.py dev --faithful          # also check every statement

Asks FinanceBench's questions, whose answers are known, and benchmarks/questions/unanswerable.json,
which the 358 filings cannot answer. It searches the published index, the same one /ask uses.
Every reply is kept in artifacts/replies, so running again is free, and --budget limits what is
ever spent there. If the model fails on any question, nothing is graded or written.

Summaries go to benchmarks/results. The answers themselves go to artifacts/answers, because
FinanceBench's licence does not allow publishing its questions here.
"""

import argparse
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from filings_common import FILINGS, RESULTS, split_of

from hybridsearch.bundle import FILINGS_MANIFEST, fetch
from hybridsearch.evaluation.batch import in_parallel
from hybridsearch.evaluation.cached_model import CachedModel
from hybridsearch.evaluation.judge import is_correct, is_faithful
from hybridsearch.evaluation.pages import mean_with_ci
from hybridsearch.onnx_models import OnnxPassageEncoder
from hybridsearch.rag.answer import PROMPT_VERSION, SYSTEM, Answer, Answerer, build_prompt
from hybridsearch.rag.claude import ANSWER_MODEL, PRICES, Claude
from hybridsearch.rag.financebench import (
    Question,
    download_questions,
    load_filings,
    load_questions,
)
from hybridsearch.rag.llm import Reply
from hybridsearch.rag.rewrite import write_searches
from hybridsearch.rag.service import open_search

REPLIES = Path("artifacts/replies")
ANSWERS = Path("artifacts/answers")
UNANSWERABLE = Path(__file__).parent / "questions/unanswerable.json"
PARALLEL = 8
# Eight long prompts at once go over the rate limit of a new account, so wait as often as needed.
RETRIES = 50
# Only for --estimate. Claude splits tables into more tokens than the encoder's tokenizer does,
# and the length of a reply is a guess until the first run.
TOKENS_PER_ENCODER_TOKEN = 1.5
REPLY_TOKENS = 1500


class NoModel:
    """For --estimate, which only looks at the prompts."""

    name = "none"


def load_split(split: str) -> tuple[list[Question], list[dict[str, str]]]:
    download_questions(FILINGS)
    filings = load_filings(FILINGS)
    answerable = [q for q in load_questions(FILINGS) if split_of(q, filings) == split]
    unanswerable = [q for q in json.loads(UNANSWERABLE.read_text()) if q["split"] == split]
    return answerable, unanswerable


def estimate(
    answerer: Answerer, questions: list[str], model: str, count: Callable[[str], int]
) -> None:
    prompts = [SYSTEM + build_prompt(q, answerer.sources(q)) for q in questions]
    tokens = [count(prompt) * TOKENS_PER_ENCODER_TOKEN for prompt in prompts]
    input_price, output_price = PRICES[model]
    dollars = sum(t * input_price + REPLY_TOKENS * output_price for t in tokens) / 1e6
    print(
        f"{len(questions)} questions, about {np.mean(tokens):,.0f} tokens each and at most "
        f"{max(tokens):,.0f}: about ${dollars:.2f} for the answers with {model}"
    )


def grade(question: Question, answer: Answer, judge: CachedModel, faithful: bool) -> dict:
    evidence = {(e.doc_id, e.page) for e in question.evidence}
    given = {(s.doc_id, s.page) for s in answer.sources}
    row: dict[str, Any] = {
        "id": question.question_id,
        "answered": answer.text is not None,
        "evidence_given": evidence <= given,
        "correct": False,
    }
    if answer.text is not None:
        verdict = is_correct(judge, question.text, question.answer, answer.text)
        row["correct"] = verdict["correct"]
        row["why"] = verdict["explanation"]
        row["cites_evidence"] = bool(evidence & {(c.doc_id, c.page) for c in answer.citations})
        if faithful:
            row |= is_faithful(judge, question.text, answer)
    return row


def summarise(
    questions: list[Question],
    rows: list[dict],
    answers: list[Answer],
    no_answer: list[dict[str, str]],
    no_answer_replies: list[Answer],
    rewrites: list[Reply],
) -> dict[str, Any]:
    def over(name: str, among: str | None = None) -> list[float] | None:
        """Share of the answerable questions, or of those where `among` holds, with 95% interval."""
        kept = [(r, q) for r, q in zip(rows, questions, strict=True) if not among or r[among]]
        if not kept or name not in kept[0][0]:
            return None
        return mean_with_ci([float(r[name]) for r, _ in kept], [q for _, q in kept])

    everything = [a for a in [*answers, *no_answer_replies] if a.reply]
    kept = sum(len(a.citations) for a in answers)
    dropped = sum(len(a.rejected) for a in answers)
    refused = Counter(
        q["kind"] for q, a in zip(no_answer, no_answer_replies, strict=True) if a.text is None
    )
    seconds = [a.reply.seconds for a in everything]
    cost = sum(a.reply.cost_usd for a in everything) + sum(r.cost_usd for r in rewrites)
    return {
        "questions": len(questions),
        "evidence_given": over("evidence_given"),
        "answered": over("answered"),
        "correct": over("correct"),
        "correct_if_answered": over("correct", "answered"),
        "correct_if_evidence_given": over("correct", "evidence_given"),
        "faithful_if_answered": over("faithful", "answered"),
        "cites_evidence_if_answered": over("cites_evidence", "answered"),
        "citations": kept + dropped,
        "citations_found_on_page": kept / (kept + dropped) if kept + dropped else None,
        "unanswerable": {
            "questions": dict(Counter(q["kind"] for q in no_answer)),
            "abstained": dict(refused),
        },
        "reasons_for_no_answer": dict(Counter(a.reason for a in answers if a.reason)),
        "cost_usd_per_question": cost / (len(answers) + len(no_answer_replies)),
        "input_tokens": float(np.mean([a.reply.input_tokens for a in everything])),
        "output_tokens": float(np.mean([a.reply.output_tokens for a in everything])),
        "model_seconds": {f"p{p}": float(np.percentile(seconds, p)) for p in (50, 95)},
        "rewriting_seconds_p50": float(np.median([r.seconds for r in rewrites]))
        if rewrites
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--model", choices=PRICES, default=ANSWER_MODEL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--pages", type=int, default=20)
    parser.add_argument("--rewrite", action="store_true", help="let the model write the searches")
    parser.add_argument("--judge", choices=PRICES, default="claude-sonnet-5-6")
    parser.add_argument("--faithful", action="store_true")
    parser.add_argument("--budget", type=float, default=5, help="dollars, over all runs")
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--service-dir", type=Path, default=Path("artifacts/service"))
    parser.add_argument("--bundle-url", default=os.environ.get("HYBRIDSEARCH_BUNDLE_URL"))
    args = parser.parse_args()

    questions, no_answer = load_split(args.split)
    folder = fetch(args.service_dir, args.bundle_url, manifest_file=FILINGS_MANIFEST)
    search = open_search(folder, os.cpu_count() or 1)
    texts = [q.text for q in questions] + [q["question"] for q in no_answer]
    if args.estimate:
        count = OnnxPassageEncoder(folder / "encoder", 1).count_tokens
        estimate(Answerer(search, NoModel(), args.pages), texts, args.model, count)
        return

    searches: list[list[str]] = [[] for _ in texts]
    rewrites: list[Reply] = []
    if args.rewrite:
        rewriter = CachedModel(Claude(args.model, "low", RETRIES), REPLIES, args.budget)
        rewrites = in_parallel(lambda text: write_searches(rewriter, text), texts, PARALLEL)
        searches = [reply.data["searches"] for reply in rewrites]
        print(f"searches written, ${rewriter.spent_usd:.2f} spent so far", flush=True)

    model = CachedModel(Claude(args.model, args.effort, RETRIES), REPLIES, args.budget)
    answerer = Answerer(search, model, args.pages)
    sources = [answerer.sources(*pair) for pair in zip(texts, searches, strict=True)]
    answers = in_parallel(
        lambda pair: answerer.answer(*pair), list(zip(texts, sources, strict=True)), PARALLEL
    )
    print(f"answers done, ${model.spent_usd:.2f} spent so far", flush=True)
    judge = CachedModel(Claude(args.judge, "low", RETRIES), REPLIES, args.budget)
    rows = in_parallel(
        lambda pair: grade(*pair, judge, args.faithful),
        list(zip(questions, answers[: len(questions)], strict=True)),
        PARALLEL,
    )
    print(f"grading done, ${judge.spent_usd:.2f} spent so far")

    summary = {
        "answers_by": model.name,
        "prompt_version": PROMPT_VERSION,
        "pages": args.pages,
        "searches_by": rewriter.name if args.rewrite else None,
        "judge": judge.name,
        **summarise(
            questions,
            rows,
            answers[: len(questions)],
            no_answer,
            answers[len(questions) :],
            rewrites,
        ),
        "rows": [{k: v for k, v in r.items() if k not in ("why", "statements")} for r in rows],
    }
    name = f"answers_{args.split}_{args.model}_{args.effort}_{args.pages}"
    name += "_rewrite" if args.rewrite else ""
    name += f"_v{PROMPT_VERSION}"
    (RESULTS / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    ANSWERS.mkdir(parents=True, exist_ok=True)
    details = [
        {
            "question": q.text,
            "reference": q.answer,
            "answer": a.text,
            "reason": a.reason,
            "working": a.working,
            "searches": words,
            "citations": [asdict(c) for c in a.citations],
            "rejected_citations": a.rejected,
            "sources": [f"{s.doc_id} page {s.page + 1}" for s in a.sources],
            **row,
        }
        for q, a, row, words in zip(questions, answers, rows, searches, strict=False)
    ] + [
        {**q, "answer": a.text, "reason": a.reason, "working": a.working}
        for q, a in zip(no_answer, answers[len(questions) :], strict=True)
    ]
    (ANSWERS / f"{name}.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), "utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
