"""An inverted index: for each term, which documents contain it and how often.

Layout
------
All posting lists sit end to end in two flat arrays, and `offsets` says where each
term's list starts and stops:

    doc_ids[offsets[t] : offsets[t + 1]]   documents containing term t, ascending
    tfs    [offsets[t] : offsets[t + 1]]   how often t occurs in each of them

One Python list per term would need an object per posting, roughly ten times the
memory, and could not be scored with vectorised numpy.
"""

import json
from array import array
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ARRAYS = ("offsets", "doc_ids", "tfs", "doc_lens")
_EMPTY_DOCS = np.empty(0, dtype=np.int32)
_EMPTY_TFS = np.empty(0, dtype=np.uint16)


@dataclass(frozen=True)
class InvertedIndex:
    vocab: dict[str, int]  # term -> term id
    offsets: np.ndarray  # int64, len(vocab) + 1
    doc_ids: np.ndarray  # int32, one per posting
    tfs: np.ndarray  # uint16, one per posting
    doc_lens: np.ndarray  # int32, tokens per document
    external_ids: list[str]  # doc id -> product id

    @property
    def n_docs(self) -> int:
        return len(self.doc_lens)

    @property
    def n_postings(self) -> int:
        return len(self.doc_ids)

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (doc_ids, term frequencies) for a term; empty arrays if unseen."""
        term_id = self.vocab.get(term)
        if term_id is None:
            return _EMPTY_DOCS, _EMPTY_TFS
        start, stop = self.offsets[term_id], self.offsets[term_id + 1]
        return self.doc_ids[start:stop], self.tfs[start:stop]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in _ARRAYS:
            np.save(directory / f"{name}.npy", getattr(self, name))
        # Dict order is insertion order, which is term-id order.
        (directory / "vocab.json").write_text(json.dumps(list(self.vocab)))
        (directory / "external_ids.json").write_text(json.dumps(self.external_ids))

    @classmethod
    def load(cls, directory: Path, mmap: bool = False) -> "InvertedIndex":
        """Read a saved index. With `mmap`, processes on one machine share the arrays."""
        mode = "r" if mmap else None
        arrays = {name: np.load(directory / f"{name}.npy", mmap_mode=mode) for name in _ARRAYS}
        terms = json.loads((directory / "vocab.json").read_text())
        return cls(
            vocab={term: i for i, term in enumerate(terms)},
            external_ids=json.loads((directory / "external_ids.json").read_text()),
            **arrays,
        )


def build_index(docs: Iterable[tuple[str, Sequence[str]]]) -> InvertedIndex:
    """Build an index from a stream of (external id, tokens).

    1. Read documents in order and record one (term, doc, tf) triple per distinct term.
    2. Sort the triples by term, so each term's postings become one contiguous run.
    """
    vocab: dict[str, int] = {}
    external_ids: list[str] = []
    doc_lens = array("i")
    post_terms, post_docs, post_tfs = array("i"), array("i"), array("i")

    for doc_id, (external_id, tokens) in enumerate(docs):
        external_ids.append(external_id)
        doc_lens.append(len(tokens))
        for term, tf in Counter(tokens).items():
            post_terms.append(vocab.setdefault(term, len(vocab)))
            post_docs.append(doc_id)
            post_tfs.append(tf)

    terms = np.frombuffer(post_terms, dtype=np.int32)
    docs_ = np.frombuffer(post_docs, dtype=np.int32)
    tfs = np.frombuffer(post_tfs, dtype=np.int32)
    max_tf = np.iinfo(np.uint16).max
    if len(tfs) and tfs.max() > max_tf:
        raise ValueError(f"term frequency {tfs.max()} does not fit in uint16")

    # Triples were written in doc order, and a stable sort keeps that order among
    # equal terms. So every posting list comes out sorted by doc id for free.
    order = np.argsort(terms, kind="stable")
    doc_freqs = np.bincount(terms, minlength=len(vocab))
    offsets = np.concatenate(([0], np.cumsum(doc_freqs))).astype(np.int64)

    return InvertedIndex(
        vocab=vocab,
        offsets=offsets,
        doc_ids=docs_[order],
        tfs=tfs[order].astype(np.uint16),
        doc_lens=np.array(doc_lens, dtype=np.int32),
        external_ids=external_ids,
    )


def merge(indexes: Sequence[InvertedIndex]) -> InvertedIndex:
    """One index holding the documents of all, in order. Gives what `build_index` would give for
    the same documents, but without reading their text again."""
    vocab: dict[str, int] = {}
    terms, docs, first_doc = [], [], 0
    for index in indexes:
        new_ids = np.array([vocab.setdefault(t, len(vocab)) for t in index.vocab], dtype=np.int32)
        terms.append(np.repeat(new_ids, np.diff(index.offsets)))
        docs.append(index.doc_ids + np.int32(first_doc))
        first_doc += index.n_docs
    all_terms = np.concatenate(terms)
    order = np.argsort(all_terms, kind="stable")  # as in build_index, keeps documents in order
    doc_freqs = np.bincount(all_terms, minlength=len(vocab))
    return InvertedIndex(
        vocab=vocab,
        offsets=np.concatenate(([0], np.cumsum(doc_freqs))).astype(np.int64),
        doc_ids=np.concatenate(docs)[order],
        tfs=np.concatenate([index.tfs for index in indexes])[order],
        doc_lens=np.concatenate([index.doc_lens for index in indexes]),
        external_ids=[external_id for index in indexes for external_id in index.external_ids],
    )
