"""Compare the automatic judge with a person's labels for the same answers.

    uv run python benchmarks/judge_check.py sheet <answers file>
    (fill in the last column of the sheet, y or n)
    uv run python benchmarks/judge_check.py score <answers file>

The answers file is one that benchmarks/answers.py wrote to artifacts/answers. The sheet does not
show what the judge decided, because seeing it would pull the labels towards it.
"""

import argparse
import csv
import json
import random
from pathlib import Path

from filings_common import RESULTS

from hybridsearch.evaluation.judge import agreement

COLUMNS = ("id", "question", "reference", "answer", "correct (y/n)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["sheet", "score"])
    parser.add_argument("answers", type=Path)
    parser.add_argument("--labels", type=int, default=50)
    args = parser.parse_args()
    sheet = args.answers.with_suffix(".labels.csv")
    # The unanswerable questions have no reference, and an answer that was not given has no text.
    answers = [a for a in json.loads(args.answers.read_text("utf-8")) if a.get("answered")]

    if args.action == "sheet":
        if sheet.exists():
            raise SystemExit(f"{sheet} exists. Delete it first if its labels are not needed.")
        sample = random.Random(0).sample(answers, min(args.labels, len(answers)))
        with sheet.open("w", newline="", encoding="utf-8-sig") as file:  # so Excel reads UTF-8
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows([a["id"], a["question"], a["reference"], a["answer"]] for a in sample)
        print(sheet)
        return

    # Excel may save in another encoding. Only the ids and labels are read, which are plain ASCII.
    with sheet.open(newline="", encoding="utf-8-sig", errors="replace") as file:
        labels = {
            row["id"]: (row[COLUMNS[-1]] or "").strip().lower() for row in csv.DictReader(file)
        }
    if wrong := [i for i, label in labels.items() if label not in ("y", "n")]:
        raise SystemExit(f"these need y or n: {', '.join(wrong)}")
    judged = {a["id"]: a["correct"] for a in answers}
    pairs = [(judged[i], label == "y") for i, label in labels.items()]
    result = agreement(*zip(*pairs, strict=True)) | {
        "correct_by_judge": sum(judge for judge, _ in pairs) / len(pairs),
        "correct_by_person": sum(person for _, person in pairs) / len(pairs),
        "answers": args.answers.stem,
        "labels_by_id": {i: {"judge": judged[i], "person": y == "y"} for i, y in labels.items()},
    }
    (RESULTS / "judge_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
