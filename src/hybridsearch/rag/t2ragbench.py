"""The FinQA part of T²-RAGBench: 8,280 usable questions, each about one page of an annual report.

The original FinQA questions only made sense next to their page ("what was the change in 2015?").
T²-RAGBench had a language model rewrite them so that they name the company and the year, which
makes them usable for search. Licence: CC BY 4.0. https://huggingface.co/datasets/G4KMU/t2-ragbench
"""

import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hybridsearch.rag.financebench import Evidence, Question

_REVISION = "adf7fe1541ac37351ce1142544d8e3b43010ed92"
_BASE_URL = f"https://huggingface.co/datasets/G4KMU/t2-ragbench/resolve/{_REVISION}/data/FinQA"
SPLITS = ("train", "dev", "test")


def download(folder: Path) -> None:
    """Fetch the questions and all 2,789 pages, one PDF each (600 MB)."""
    (folder / "pdfs").mkdir(parents=True, exist_ok=True)
    sources = {}
    for split in SPLITS:
        _fetch(f"{_BASE_URL}/{split}/metadata.jsonl", folder / f"{split}.jsonl")
        for row in _rows(folder, split):
            sources[_doc_id(row)] = f"{_BASE_URL}/{split}/{row['file_name']}"
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda d: _fetch(sources[d], folder / "pdfs" / f"{d}.pdf"), sources))
    print(f"{len(sources):,} pages in {folder / 'pdfs'}")


def load_questions(folder: Path, split: str) -> list[Question]:
    """The questions of one split. One test question is empty in the dataset and is left out."""
    return [
        Question(
            question_id=row["id"],
            text=row["question"],
            answer=row["program_answer"],
            doc_id=_doc_id(row),
            evidence=(Evidence(_doc_id(row), 0, row["context"], row["context"]),),
        )
        for row in _rows(folder, split)
        if row["question"].strip()
    ]


def _rows(folder: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]


def _doc_id(row: dict) -> str:
    """Names the company and the year, as the file name of a filing would."""
    company = re.sub(r"[^A-Za-z0-9]+", "_", row["company_name"]).strip("_")
    return f"{company}_{row['report_year']}_page_{row['page_number']}"


def _fetch(url: str, target: Path, attempts: int = 5) -> None:
    if target.exists():
        return
    partial = target.with_name(target.name + ".partial")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                partial.write_bytes(response.read())
            break
        except (urllib.error.URLError, TimeoutError):  # thousands of small files: some fail
            if attempt == attempts:
                raise
    partial.rename(target)
