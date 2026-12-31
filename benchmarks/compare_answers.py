"""Compare two runs of benchmarks/answers.py question by question. Free: it only reads results.

    uv run python benchmarks/compare_answers.py <first results file> <second results file>

Two intervals that overlap do not show that two systems are equally good. Both runs answered the
same questions, so the difference is taken per question first. That removes what makes a question
hard for both, and usually gives a narrower interval.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from filings_common import FILINGS, RESULTS

from hybridsearch.evaluation.pages import mean_with_ci
from hybridsearch.rag.financebench import Question, download_questions, load_questions


def paired(first: list[float], second: list[float], questions: list[Question]) -> dict[str, Any]:
    a, b = np.array(first, dtype=float), np.array(second, dtype=float)
    return {
        "questions": len(a),
        "first": float(a.mean()),
        "second": float(b.mean()),
        "gain": mean_with_ci(b - a, questions),  # with the 95% interval
        "only_first": int((a > b).sum()),
        "only_second": int((b > a).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    first, second = (json.loads(p.read_text("utf-8"))["rows"] for p in (args.first, args.second))
    if [r["id"] for r in first] != [r["id"] for r in second]:
        raise SystemExit("the two files are not about the same questions")
    download_questions(FILINGS)
    by_id = {q.question_id: q for q in load_questions(FILINGS)}
    questions = [by_id[r["id"]] for r in first]

    def compare(value, kept=lambda a, b: True) -> dict[str, Any] | None:
        rows = [(a, b, q) for a, b, q in zip(first, second, questions, strict=True) if kept(a, b)]
        if not rows:
            return None
        return paired(
            [value(a) for a, _, _ in rows], [value(b) for _, b, _ in rows], [q for _, _, q in rows]
        )

    result = {
        "first": args.first.stem,
        "second": args.second.stem,
        "evidence_given": compare(lambda r: r["evidence_given"]),
        "answered": compare(lambda r: r["answered"]),
        "correct": compare(lambda r: r["correct"]),
        "answered_wrongly": compare(lambda r: r["answered"] and not r["correct"]),
        # A wrong figure does more harm than no answer, so it costs two points (decision 53).
        "score": compare(lambda r: r["correct"] - 2 * (r["answered"] and not r["correct"])),
        # Same evidence in front of the model, so a loss here means the extra pages distracted it.
        "correct_if_both_had_the_evidence": compare(
            lambda r: r["correct"], lambda a, b: a["evidence_given"] and b["evidence_given"]
        ),
    }
    name = f"comparison_{args.first.stem}_vs_{args.second.stem}.json"
    (RESULTS / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
