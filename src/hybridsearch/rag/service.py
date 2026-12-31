"""Opens the published filing index and connects it to a language model."""

import json
from pathlib import Path

from hybridsearch.onnx_models import OnnxPassageEncoder
from hybridsearch.rag.answer import Answerer
from hybridsearch.rag.filing_index import FilingIndex
from hybridsearch.rag.llm import LanguageModel
from hybridsearch.rag.search import Filing, FilingSearch, Scope

ENCODER = "encoder"
INDEX = "index"
FILINGS = "filings.json"  # {document id: [company, year]}


def open_search(folder: Path, threads: int) -> FilingSearch:
    """`folder` holds what scripts/make_filings_bundle.py puts together."""
    known = json.loads((folder / FILINGS).read_text())
    scope = Scope({doc_id: Filing(company, year) for doc_id, (company, year) in known.items()})
    encoder = OnnxPassageEncoder(folder / ENCODER, threads)
    return FilingSearch(FilingIndex(folder / INDEX, encoder), scope)


def open_answerer(folder: Path, threads: int, model: LanguageModel) -> Answerer:
    return Answerer(open_search(folder, threads), model)
