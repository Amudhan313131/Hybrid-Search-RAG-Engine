"""FinanceBench: 150 questions about company filings, with the pages that answer them.

The questions are licensed CC BY-NC 4.0 (non-commercial use only), so they are downloaded and
never committed. The filings are public documents of the companies.
"""

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from hybridsearch.rag.search import Filing

# Pinning the commit pins every file.
_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
_BASE_URL = f"https://raw.githubusercontent.com/patronus-ai/financebench/{_COMMIT}"
_QUESTIONS = "financebench_open_source.jsonl"
_FILINGS = "financebench_document_information.jsonl"


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    page: int  # counts from 0
    text: str  # the part of the page that answers the question
    page_text: str  # the whole page, as the dataset's authors extracted it


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    answer: str
    doc_id: str
    evidence: tuple[Evidence, ...]


def download(folder: Path, everything: bool = False) -> None:
    """Fetch the questions and the 84 filings they are about (159 MB).

    With `everything`, fetch all 360 filings that the dataset lists, which makes finding the
    right page harder. Two of them are damaged and cannot be opened. The repository also has 8
    PDFs that are not on the list. Five are copies of others under a different name, and finding
    a copy would wrongly count as a mistake.
    """
    pdfs = folder / ("all-pdfs" if everything else "pdfs")
    pdfs.mkdir(parents=True, exist_ok=True)
    download_questions(folder)
    if everything:
        doc_ids = sorted(load_filings(folder))
    else:
        doc_ids = sorted({question.doc_id for question in load_questions(folder)})
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda d: _fetch(f"pdfs/{d}.pdf", pdfs / f"{d}.pdf"), doc_ids))
    print(f"{len(doc_ids)} filings in {pdfs}")


def download_questions(folder: Path) -> None:
    """Only the questions and the list of filings, without the PDFs."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in (_QUESTIONS, _FILINGS):
        _fetch(f"data/{name}", folder / name)


def _fetch(name: str, target: Path) -> None:
    if target.exists():
        return
    partial = target.with_name(target.name + ".partial")
    url = f"{_BASE_URL}/{urllib.parse.quote(name)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        partial.write_bytes(response.read())
    partial.rename(target)


def load_filings(folder: Path) -> dict[str, Filing]:
    """Whose filing it is and which year it covers, for every filing on the dataset's list.
    Empty if the dataset has not been downloaded."""
    if not (folder / _FILINGS).exists():
        return {}
    rows = [json.loads(line) for line in (folder / _FILINGS).read_text("utf-8").splitlines()]
    return {row["doc_name"]: Filing(row["company"], int(row["doc_period"])) for row in rows}


def load_questions(folder: Path) -> list[Question]:
    rows = [json.loads(line) for line in (folder / _QUESTIONS).read_text("utf-8").splitlines()]
    return [
        Question(
            question_id=row["financebench_id"],
            text=row["question"],
            answer=row["answer"],
            doc_id=row["doc_name"],
            evidence=tuple(
                Evidence(
                    e["doc_name"],
                    e["evidence_page_num"],
                    e["evidence_text"],
                    e["evidence_text_full_page"],
                )
                for e in row["evidence"]
            ),
        )
        for row in rows
    ]
