"""Ranking metrics for one query, and confidence intervals over many.

A ranking is a list of document ids, best first. `gains` maps each labelled document
to how useful it is; a document with no label has gain 0.
"""

from collections.abc import Mapping, Sequence, Set

import numpy as np


def _dcg(gains: Sequence[float]) -> float:
    """Sum of gains, each divided by log2(rank + 1), so lower ranks count for less."""
    return float(sum(g / np.log2(rank + 1) for rank, g in enumerate(gains, 1)))


def ndcg(ranking: Sequence[int], gains: Mapping[int, float], k: int | None = None) -> float:
    """DCG of the ranking divided by the DCG of the best possible ranking, in [0, 1].

    `k=None` scores the whole list. Returns 0 if no document has any gain, as trec_eval does.
    """
    ideal = _dcg(sorted(gains.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return _dcg([gains.get(d, 0.0) for d in ranking[:k]]) / ideal


def random_ndcg(gains: Mapping[int, float], k: int | None = None) -> float:
    """The exact average nDCG of ordering the labelled documents at random.

    In a random order every position holds the average gain, so no sampling is needed.
    """
    values = list(gains.values())
    ideal = _dcg(sorted(values, reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return _dcg([float(np.mean(values))] * len(values[:k])) / ideal


def recall(ranking: Sequence[int], relevant: Set[int], k: int) -> float:
    """Share of the relevant documents found in the top k; NaN if there are none."""
    if not relevant:
        return float("nan")
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def judged_share(ranking: Sequence[int], gains: Mapping[int, float], k: int) -> float:
    """Share of the top k that has a label. Low means the other metrics are guessing."""
    return sum(d in gains for d in ranking[:k]) / k


def mean_with_ci(
    values: Sequence[float], resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval, ignoring NaN.

    The queries are a sample of all possible queries. Redrawing them with replacement many
    times shows how much the mean would move with a different sample. To compare two
    systems, pass the per-query differences: that cancels out how hard each query is.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(low), float(high)
