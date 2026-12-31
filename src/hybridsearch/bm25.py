"""BM25 ranking over an inverted index.

    score(q, d) = sum over query terms t of   idf(t) * tf / (tf + K_d)

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))      rare terms count for more
    K_d    = k1 * (1 - b + b * len(d) / avg_len)      long documents are discounted

This is Lucene's form. The textbook version multiplies by (k1 + 1); that is the same
constant for every document, so it changes scores but never the ranking.
"""

from typing import NamedTuple

import numpy as np

from hybridsearch.inverted_index import InvertedIndex


class Hit(NamedTuple):
    doc_id: int
    score: float


class BM25:
    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError(f"need k1 > 0 and 0 <= b <= 1, got k1={k1}, b={b}")
        self.index = index
        total_len = int(index.doc_lens.sum())
        avg_len = total_len / index.n_docs if total_len else 1.0
        # K_d does not depend on the query, so compute it once per document.
        self._length_norm = k1 * (1 - b + b * index.doc_lens / avg_len)

    def idf(self, doc_freq: int) -> float:
        return float(np.log1p((self.index.n_docs - doc_freq + 0.5) / (doc_freq + 0.5)))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """Score every document, one query term at a time."""
        scores = np.zeros(self.index.n_docs)
        for term in query_tokens:  # a repeated query term counts once per repeat
            docs, tfs = self.index.postings(term)
            if len(docs) == 0:
                continue
            # `scores[docs] += x` drops updates when docs has duplicates. It is safe
            # here because a document appears at most once in a posting list.
            scores[docs] += self.idf(len(docs)) * tfs / (tfs + self._length_norm[docs])
        return scores

    def search(
        self, query_tokens: list[str], k: int = 10, allowed: np.ndarray | None = None
    ) -> list[Hit]:
        """Return the k best matches; equal scores are ordered by doc id.

        `allowed` has one True or False per document, and only True ones are returned. Scores
        do not depend on it: rare words are still judged over the whole index.
        """
        scores = self.scores(query_tokens)
        return top_k(scores if allowed is None else scores * allowed, k)


def top_k(scores: np.ndarray, k: int) -> list[Hit]:
    """Pick the k highest positive scores without sorting the whole array."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    matched = np.flatnonzero(scores > 0)
    if len(matched) > k:
        # np.partition finds the k-th largest score in O(n). Keeping everything that
        # ties with it, then sorting, makes the cut-off deterministic.
        cutoff = np.partition(scores[matched], -k)[-k]
        matched = matched[scores[matched] >= cutoff]
    order = np.lexsort((matched, -scores[matched]))[:k]
    return [Hit(int(d), float(scores[d])) for d in matched[order]]
