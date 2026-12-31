"""A search index over filings that can change one document at a time.

Each document becomes one *segment*: its chunks, their vectors and its own inverted index, in a
single file. A segment is never modified. So

    add     writes a segment
    update  replaces it
    delete  removes it

and no other document is touched. Searching needs numbers about the whole collection, such as how
many chunks contain a term, so the segments are joined in memory after a change. The joined index
depends only on which documents are present, never on how they got there. That is why the results
are the same as if everything had been indexed from scratch.

Vectors are compared one by one instead of through HNSW: see decision 34.
"""

import hashlib
import json
import os
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
from pypdfium2 import PdfiumError

from hybridsearch.bm25 import BM25, Hit
from hybridsearch.inverted_index import InvertedIndex, build_index, merge
from hybridsearch.rag.chunk import Chunk, chunk_page
from hybridsearch.rag.parse import read_pages
from hybridsearch.rag.terms import filing_terms, spell_out_periods

# Stored with every segment. Raise it when parsing, chunking or tokenizing changes,
# so that old segments are rebuilt.
_FORMAT = 2
_SAFE_NAME = re.compile(r"[\w-][\w.-]*")  # it becomes a file name
_POSTINGS = ("offsets", "doc_ids", "tfs", "doc_lens")


class PassageEncoder(Protocol):
    name: str
    max_tokens: int

    def count_tokens(self, text: str) -> int: ...
    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_query(self, query: str) -> np.ndarray: ...


@dataclass(frozen=True)
class FilingConfig:
    """Defaults chosen on FinQA: benchmarks/tune_filing_search.py."""

    chunk_tokens: int = 128
    with_title: bool = True  # search every chunk together with its document's name
    k1: float = 0.6
    b: float = 1.0


@dataclass(frozen=True)
class Segment:
    doc_id: str
    encoding: str  # how a chunk becomes a vector: which encoder, and with the title or not
    pdf_hash: str
    settings_hash: str  # of everything else that decides what the segment contains
    chunks: list[Chunk]
    vectors: np.ndarray  # one row per chunk
    postings: InvertedIndex


class Passage(NamedTuple):
    doc_id: str
    page: int  # counts from 0
    number: int  # position of the chunk in its document
    text: str
    score: float


class Joined:
    """All segments as one, ready to search. Rows count through the chunks of every segment."""

    def __init__(self, segments: Sequence[Segment], k1: float, b: float):
        self.segments = segments
        self.bm25 = BM25(merge([s.postings for s in segments]), k1, b)
        self.vectors = np.concatenate([s.vectors for s in segments])
        self.chunks = [(s.doc_id, number, c) for s in segments for number, c in enumerate(s.chunks)]

    def page_text(self, doc_id: str, page: int) -> str:
        """All chunks of a page. A table that was split has its column titles in every part."""
        [segment] = [s for s in self.segments if s.doc_id == doc_id]
        return "\n".join(chunk.text for chunk in segment.chunks if chunk.page == page)

    def rows_of(self, documents: Collection[str] | None) -> np.ndarray | None:
        """Which rows belong to these documents. None means no restriction."""
        if documents is None:
            return None
        sizes = [len(s.chunks) for s in self.segments]
        return np.repeat([s.doc_id in documents for s in self.segments], sizes)

    def nearest(self, vector: np.ndarray, k: int, allowed: np.ndarray | None = None) -> list[Hit]:
        """Exact search. Equal scores are ordered by row, as in BM25."""
        scores = self.vectors @ vector
        if allowed is not None:
            scores[~allowed] = -np.inf
            k = min(k, int(allowed.sum()))
        k = min(k, len(scores))
        if k == 0:
            return []
        candidates = np.flatnonzero(scores >= np.partition(scores, -k)[-k])
        order = np.lexsort((candidates, -scores[candidates]))[:k]
        return [Hit(int(row), float(scores[row])) for row in candidates[order]]

    def passages(self, hits: Sequence[Hit]) -> list[Passage]:
        found = [(*self.chunks[hit.doc_id], hit.score) for hit in hits]
        return [Passage(doc, chunk.page, n, chunk.text, score) for doc, n, chunk, score in found]


def title_of(doc_id: str) -> str:
    """ "3M_2018_10K" becomes "3M 2018 10K". A table rarely says whose it is, so every chunk
    is searched together with this title."""
    return doc_id.replace("_", " ")


class FilingIndex:
    """Reads and writes one folder. Only one process may write to it at a time."""

    def __init__(self, folder: Path, encoder: PassageEncoder, config: FilingConfig | None = None):
        self.config = config or FilingConfig()
        self.folder = folder
        self._encoder = encoder
        folder.mkdir(parents=True, exist_ok=True)
        for leftover in folder.glob("*.partial"):  # from a write that was interrupted
            leftover.unlink()
        # Always in order of document id, so equal scores are ordered the same way however
        # the index came about.
        self._segments = [_read(path) for path in folder.glob("*.npz")]
        self._segments.sort(key=lambda s: s.doc_id)
        self._joined: Joined | None = None

    @property
    def segments(self) -> list[Segment]:
        return self._segments

    def add(self, pdf: Path) -> str:
        """Index a PDF under its file name. Returns "added", "updated" or "unchanged"."""
        doc_id = pdf.stem
        if not _SAFE_NAME.fullmatch(doc_id):
            raise ValueError(f"file name {pdf.name!r} may only have letters, digits, _ . and -")
        old = next((s for s in self._segments if s.doc_id == doc_id), None)
        with pdf.open("rb") as file:
            pdf_hash = hashlib.file_digest(file, "sha256").hexdigest()
        now = (self._encoding(), pdf_hash, self._settings_hash())
        if old and (old.encoding, old.pdf_hash, old.settings_hash) == now:
            return "unchanged"
        segment = self._build(pdf, pdf_hash, old)
        _write(self._path(doc_id), segment)
        self._replace(doc_id, [segment])
        return "updated" if old else "added"

    def remove(self, doc_id: str) -> None:
        if all(s.doc_id != doc_id for s in self._segments):
            raise KeyError(doc_id)
        self._path(doc_id).unlink()
        self._replace(doc_id, [])

    def sync(
        self, pdf_dir: Path, progress: Callable[[str, str], None] = lambda doc_id, action: None
    ) -> None:
        """Make the index match a folder of PDFs. One bad file does not stop the rest."""
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"no PDFs in {pdf_dir}")  # more likely a typo than a wish
        for doc_id in {s.doc_id for s in self._segments} - {pdf.stem for pdf in pdfs}:
            self.remove(doc_id)
            progress(doc_id, "removed")
        for pdf in pdfs:
            try:
                progress(pdf.stem, self.add(pdf))
            except ValueError as problem:
                progress(pdf.stem, f"skipped: {problem}")

    @property
    def joined(self) -> Joined:
        """Built on the first search after a change. An index with no documents has none."""
        segments, joined = self._segments, self._joined
        # Compares the list instead of using a flag. If an update lands while a search is still
        # joining the old segments, the next search must not take that for the new state.
        if joined is None or joined.segments is not segments:
            joined = self._joined = Joined(segments, self.config.k1, self.config.b)
        return joined

    def search_bm25(self, query: str, k: int = 10) -> list[Passage]:
        if not self._segments:
            return []
        joined = self.joined  # an update swaps it, so this search is unaffected
        return joined.passages(joined.bm25.search(filing_terms(query), k))

    def search_vectors(self, query: str, k: int = 10) -> list[Passage]:
        if not self._segments:
            return []
        joined = self.joined
        return joined.passages(joined.nearest(self.encode_query(query), k))

    def encode_query(self, query: str) -> np.ndarray:
        return self._encoder.encode_query(spell_out_periods(query))

    def _build(self, pdf: Path, pdf_hash: str, old: Segment | None) -> Segment:
        try:
            pages = read_pages(pdf)
        except PdfiumError as error:
            raise ValueError(f"{pdf} cannot be opened: {error}") from error
        title = title_of(pdf.stem) + "\n" if self.config.with_title else ""
        count = self._encoder.count_tokens
        room = min(self.config.chunk_tokens, self._encoder.max_tokens - 2) - count(title)
        chunks = [
            chunk
            for page, blocks in enumerate(pages)
            for chunk in chunk_page(blocks, page, count, room)
        ]
        if not chunks:
            raise ValueError(f"{pdf} has no text. It may be a scan, which would need OCR.")
        texts = [title + chunk.text for chunk in chunks]
        return Segment(
            pdf.stem,
            self._encoding(),
            pdf_hash,
            self._settings_hash(),
            chunks,
            self._encode(texts, title, old),
            build_index((str(i), filing_terms(text)) for i, text in enumerate(texts)),
        )

    def _encode(self, texts: list[str], title: str, old: Segment | None) -> np.ndarray:
        """Encoding is the slow step, so keep the vectors of chunks that did not change."""
        known: dict[str, np.ndarray] = {}
        if old and old.encoding == self._encoding():
            texts_before = (title + chunk.text for chunk in old.chunks)
            known = dict(zip(texts_before, old.vectors, strict=True))
        new = [text for text in dict.fromkeys(texts) if text not in known]
        known.update(zip(new, self._encoder.encode_passages(new), strict=True))
        return np.array([known[text] for text in texts], dtype=np.float32)

    def _encoding(self) -> str:
        return f"{self._encoder.name}{' with title' if self.config.with_title else ''}"

    def _settings_hash(self) -> str:
        settings = {
            "format": _FORMAT,
            "chunk_tokens": self.config.chunk_tokens,
        }
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]

    def _path(self, doc_id: str) -> Path:
        return self.folder / f"{doc_id}.npz"

    def _replace(self, doc_id: str, new: list[Segment]) -> None:
        kept = [s for s in self._segments if s.doc_id != doc_id]
        self._segments = sorted(kept + new, key=lambda s: s.doc_id)


def _write(path: Path, segment: Segment) -> None:
    """Write to the side and rename, so a crash leaves either the old file or the new one."""
    details = {
        "doc_id": segment.doc_id,
        "encoding": segment.encoding,
        "pdf_hash": segment.pdf_hash,
        "settings_hash": segment.settings_hash,
        "pages": [chunk.page for chunk in segment.chunks],
        "texts": [chunk.text for chunk in segment.chunks],
        "vocab": list(segment.postings.vocab),
    }
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        np.savez(
            file,
            details=np.frombuffer(json.dumps(details).encode(), dtype=np.uint8),
            vectors=segment.vectors,
            **{name: getattr(segment.postings, name) for name in _POSTINGS},
        )
        file.flush()
        os.fsync(file.fileno())
    partial.replace(path)


def _read(path: Path) -> Segment:
    with np.load(path) as saved:
        details = json.loads(saved["details"].tobytes())
        chunks = [Chunk(p, t) for p, t in zip(details["pages"], details["texts"], strict=True)]
        postings = InvertedIndex(
            vocab={term: i for i, term in enumerate(details["vocab"])},
            external_ids=[str(i) for i in range(len(chunks))],
            **{name: saved[name] for name in _POSTINGS},
        )
        return Segment(
            details["doc_id"],
            details.get("encoding", ""),  # missing in format 1, which `add` then rebuilds
            details["pdf_hash"],
            details["settings_hash"],
            chunks,
            saved["vectors"].astype(np.float32),  # half precision in the published index
            postings,
        )
