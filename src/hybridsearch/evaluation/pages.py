"""Page-level metrics for questions about filings, and intervals that respect documents."""

from collections.abc import Sequence

import numpy as np

from hybridsearch.rag.financebench import Question

CUTOFFS = (1, 3, 5, 10, 20)

Page = tuple[str, int]  # document id and page, counting from 0


def measure(ranking: Sequence[Page], question: Question) -> dict[str, float]:
    """recall@k: share of the question's evidence pages among the first k pages.
    mrr: 1 / position of the first evidence page, 0 if it was not found."""
    wanted = {(e.doc_id, e.page) for e in question.evidence}
    positions = [i for i, page in enumerate(ranking, 1) if page in wanted]
    scores = {f"recall@{k}": sum(p <= k for p in positions) / len(wanted) for k in CUTOFFS}
    return scores | {"mrr": 1 / positions[0] if positions else 0.0}


def mean_with_ci(
    values: Sequence[float], questions: Sequence[Question], resamples: int = 2000, seed: int = 0
) -> list[float]:
    """Mean and 95% bootstrap interval, redrawing whole documents instead of questions.

    Questions about the same document tend to succeed or fail together. Treating them as
    independent would make the interval too narrow.
    """
    documents = sorted({q.doc_id for q in questions})
    number = {doc_id: i for i, doc_id in enumerate(documents)}
    group = np.array([number[q.doc_id] for q in questions])
    totals = np.bincount(group, weights=values, minlength=len(documents))
    sizes = np.bincount(group, minlength=len(documents))
    draws = np.random.default_rng(seed).integers(0, len(documents), (resamples, len(documents)))
    means = totals[draws].sum(1) / sizes[draws].sum(1)
    return [float(np.mean(values)), *map(float, np.percentile(means, [2.5, 97.5]))]
