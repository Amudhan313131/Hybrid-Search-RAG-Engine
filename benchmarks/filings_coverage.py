"""Check that every FinanceBench evidence page can be traced to chunks, and what was lost.

The dataset includes the full text of each evidence page as its authors extracted it. That is an
independent reference for our own parser. It has no table structure, so it cannot show whether
numbers are in the right column. Writes benchmarks/results/filings_coverage.json.

Needs `hybridsearch download-filings` and `hybridsearch index-filings`.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from hybridsearch.cli import FILING_INDEX_DIR, FILINGS_DIR
from hybridsearch.rag.filing_index import FilingConfig, FilingIndex
from hybridsearch.rag.financebench import load_questions

RESULTS = Path(__file__).parent / "results" / "filings_coverage.json"


def characters(text: str) -> Counter:
    """Letters and digits only, because some references have lost their spaces."""
    return Counter(re.sub(r"[\W_]", "", text.lower()))


def numbers(text: str) -> Counter:
    return Counter(re.findall(r"\d[\d,]*(?:\.\d+)?", text))


def words(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.lower()))


def share(part: Counter, whole: Counter) -> float:
    """How much of `whole` is also in `part`."""
    return (part & whole).total() / whole.total() if whole else 1.0


def has_image(page: pdfium.PdfPage) -> bool:
    return any(o.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE for o in page.get_objects(max_depth=5))


def main() -> None:
    questions = load_questions(FILINGS_DIR)
    index = FilingIndex(FILING_INDEX_DIR, encoder=None)
    chunks = defaultdict(list)
    for segment in index.segments:
        for chunk in segment.chunks:
            chunks[segment.doc_id, chunk.page].append(chunk.text)
    page_texts = {key: "\n".join(texts) for key, texts in chunks.items()}
    page_words = {key: words(text) for key, text in page_texts.items()}

    evidence = [e for question in questions for e in question.evidence]
    pages = {(e.doc_id, e.page): e.page_text for e in evidence}
    best_page_is_labelled = []
    for (doc_id, page), reference in pages.items():
        wanted = words(reference)
        overlap = {
            p: 2 * (have & wanted).total() / (have.total() + wanted.total())
            for (d, p), have in page_words.items()
            if d == doc_id
        }
        best_page_is_labelled.append(max(overlap, key=overlap.get) == page)

    texts = {key: page_texts.get(key, "") for key in pages}
    in_one_chunk = [
        max(share(words(text), words(e.text)) for text in chunks.get((e.doc_id, e.page), [""]))
        for e in evidence
    ]
    n_pages, unread = {}, []
    for path in (FILINGS_DIR / "pdfs").glob("*.pdf"):
        document = pdfium.PdfDocument(path)
        n_pages[path.stem] = len(document)
        unread += [document[p] for p in range(len(document)) if (path.stem, p) not in chunks]
    result = {
        "chunk_tokens": FilingConfig().chunk_tokens,
        "filings": len(n_pages),
        "pages": sum(n_pages.values()),
        "pages_without_text": len(unread),
        "pages_without_text_that_have_an_image": sum(map(has_image, unread)),
        "chunks": sum(len(segment.chunks) for segment in index.segments),
        "index_mb": sum(f.stat().st_size for f in FILING_INDEX_DIR.glob("*.npz")) / 1e6,
        "questions": len(questions),
        "evidence_pages": len(pages),
        "evidence_pages_with_chunks": sum(key in chunks for key in pages),
        "evidence_pages_where_the_labelled_page_matches_best": sum(best_page_is_labelled),
        "evidence_pages_with_every_letter_and_digit": sum(
            not characters(reference) - characters(texts[key]) for key, reference in pages.items()
        ),
        "evidence_pages_with_every_number": sum(
            not numbers(reference) - numbers(texts[key]) for key, reference in pages.items()
        ),
        "evidence_snippets": len(evidence),
        "snippet_words_in_best_single_chunk": {
            "median": float(np.median(in_one_chunk)),
            "snippets_at_least_90_percent": int(sum(s >= 0.9 for s in in_one_chunk)),
        },
        "pages_missing_numbers": {
            f"{doc_id} page {page}": sorted(
                (numbers(ref) - numbers(texts[doc_id, page])).elements()
            )
            for (doc_id, page), ref in pages.items()
            if numbers(ref) - numbers(texts[doc_id, page])
        },
    }
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
