"""Merge ranked lists from different search systems into one.

BM25 scores have no upper limit and cosine similarities sit in a narrow band below 1, so the
raw scores cannot simply be added. There are two standard ways round that.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from hybridsearch.bm25 import Hit


def fuse_ranks(
    lists: Sequence[Sequence[Hit]], weights: Sequence[float], c: float = 60
) -> list[Hit]:
    """Reciprocal rank fusion: ignore the scores and use positions only.

    A document earns weight / (c + rank) from each list it appears in. A large c flattens the
    difference between ranks, so being in both lists counts for more than being first in one.
    """
    totals: dict[int, float] = defaultdict(float)
    for hits, weight in zip(lists, weights, strict=True):
        for rank, hit in enumerate(hits, 1):
            totals[hit.doc_id] += weight / (c + rank)
    return _sorted_hits(totals)


def fuse_scores(lists: Sequence[Sequence[Hit]], weights: Sequence[float]) -> list[Hit]:
    """Rescale each list so its best score is 1 and its worst is 0, then add with weights.

    This keeps how far apart the scores were, which ranks throw away. A document missing from
    a list gets 0 from it.
    """
    totals: dict[int, float] = defaultdict(float)
    for hits, weight in zip(lists, weights, strict=True):
        if not hits:
            continue
        scores = [hit.score for hit in hits]
        low, high = min(scores), max(scores)
        spread = high - low
        for hit in hits:
            scaled = (hit.score - low) / spread if spread else 1.0
            totals[hit.doc_id] += weight * scaled
    return _sorted_hits(totals)


def rerank_top(
    hits: Sequence[Hit], scores: Mapping[int, float], depth: int, weight: float
) -> list[int]:
    """Re-order the first `depth` results using re-ranker scores, and leave the rest as they are.

    `weight` is the re-ranker's share of the new score. The rest comes from the score each
    result already had. At 1.0 that score is ignored, which measured worse on dev queries
    (decision 20 in docs/DECISIONS.md).
    """
    top = hits[:depth]
    judged = [Hit(h.doc_id, scores[h.doc_id]) for h in top]
    mixed = fuse_scores([judged, top], [weight, 1 - weight])
    return [h.doc_id for h in mixed] + [h.doc_id for h in hits[depth:]]


def _sorted_hits(totals: dict[int, float]) -> list[Hit]:
    """Best first; equal scores are ordered by doc id."""
    return [Hit(d, s) for d, s in sorted(totals.items(), key=lambda item: (-item[1], item[0]))]
