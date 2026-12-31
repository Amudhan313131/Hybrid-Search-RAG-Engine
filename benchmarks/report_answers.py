"""Print what is needed to understand the wrong answers of several runs. Free: it only reads files.

    uv run python benchmarks/report_answers.py <answers file> <answers file> ...

The files are the ones that benchmarks/answers.py wrote to artifacts/answers. The output has
FinanceBench's questions in it, whose licence does not allow publishing them here.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

from filings_common import FILINGS

from hybridsearch.rag.financebench import load_questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path, nargs="+")
    files = parser.parse_args().answers
    evidence = {
        q.question_id: sorted({f"{e.doc_id} page {e.page + 1}" for e in q.evidence})
        for q in load_questions(FILINGS)
    }
    runs = {}
    for letter, file in zip("ABCDEFGH", files, strict=False):
        answers = json.loads(file.read_text("utf-8"))
        runs[letter] = {a["id"]: a for a in answers if "evidence_given" in a}
        say(f"{letter} = {file.stem}")
    ids = list(runs["A"])
    if any(list(answers) != ids for answers in runs.values()):
        raise SystemExit("the files are not about the same questions")

    def outcome(run: str, i: str) -> str:
        a = runs[run][i]
        return "right" if a["correct"] else "wrong" if a["answered"] else "silent"

    def count(run: str, group: list[str]) -> str:
        found = [outcome(run, i) for i in group]
        return ", ".join(f"{found.count(o)} {o}" for o in ("right", "wrong", "silent"))

    say("\n== 1. THE SAME QUESTIONS IN BOTH RUNS ==")
    for a, b in combinations(runs, 2):
        say(f"{a} -> {b}")
        for label, before, after in [
            ("evidence in both", True, True),
            (f"evidence only in {b}", False, True),
            (f"evidence only in {a}", True, False),
            ("evidence in neither", False, False),
        ]:
            group = [
                i
                for i in ids
                if runs[a][i]["evidence_given"] == before and runs[b][i]["evidence_given"] == after
            ]
            say(f"  {label}: {len(group)} | {a}: {count(a, group)} | {b}: {count(b, group)}")

    say("\n== 2. EVERY QUESTION (R right, W wrong, - silent, + had all evidence) ==")
    for i in ids:
        marks = [
            {"right": "R", "wrong": "W", "silent": "-"}[outcome(run, i)]
            + ("+" if runs[run][i]["evidence_given"] else " ")
            for run in runs
        ]
        say(i.removeprefix("financebench_id_") + " " + " ".join(marks))

    say("\n== 3. REJECTED CITATIONS ==")
    for run, answers in runs.items():
        for i, a in answers.items():
            for c in a.get("rejected_citations", []):
                known = 1 <= c["source"] <= len(a["sources"])
                page = a["sources"][c["source"] - 1] if known else "no such source"
                say(f"{run} {i} source {c['source']} = {page}: {c['quote']}")

    say("\n== 4. WRONG ANSWERS ==")
    for i in ids:
        wrong = [run for run in runs if outcome(run, i) == "wrong"]
        if not wrong:
            continue
        first = runs[wrong[0]][i]
        say(f"\n### {i}\nQ: {first['question']}\nREFERENCE: {first['reference']}")
        say(f"EVIDENCE: {'; '.join(evidence[i])}")
        for run in runs:
            a = runs[run][i]
            where = [a["sources"].index(e) + 1 if e in a["sources"] else None for e in evidence[i]]
            say(f"[{run}] {outcome(run, i)}, evidence at positions {where}")
            if run in wrong:
                cited = dict.fromkeys(f"{c['doc_id']} page {c['page'] + 1}" for c in a["citations"])
                say(f"  answer: {a['answer']}\n  judge: {a['why']}\n  cites: {'; '.join(cited)}")
                say(f"  working: {a['working'][:500]}")
                if a.get("searches"):
                    say(f"  searches: {a['searches']}")


def say(text: str) -> None:
    print(text.encode("ascii", "backslashreplace").decode())  # survives the Windows clipboard


if __name__ == "__main__":
    main()
