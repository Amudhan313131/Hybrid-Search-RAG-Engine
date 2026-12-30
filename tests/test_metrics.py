import math

import numpy as np
import pytest
import pytrec_eval

from hybridsearch.evaluation.metrics import (
    judged_share,
    mean_with_ci,
    ndcg,
    random_ndcg,
    recall,
)


def test_ndcg_worked_example():
    """Ranked S, E, I against an ideal of E, S, I. Checked by hand; see docs/ndcg-trace.md."""
    gains = {10: 1.0, 11: 0.1, 12: 0.0}
    assert ndcg([11, 10, 12], gains) == pytest.approx(0.6876, abs=1e-4)
    assert ndcg([10, 11, 12], gains) == 1.0


def test_unlabelled_documents_take_up_a_rank_but_earn_nothing():
    assert ndcg([99, 10], {10: 1.0}) == pytest.approx(1 / math.log2(3))


def test_ndcg_and_recall_match_trec_eval():
    """trec_eval needs whole-number gains, so scale by 100. The scale cancels in nDCG."""
    rng = np.random.default_rng(0)
    qrels, runs, ours = {}, {}, {}
    for q in range(200):
        docs = rng.permutation(60)
        labelled = docs[: rng.integers(1, 40)].tolist()
        grades = dict(
            zip(labelled, rng.choice([100, 10, 1, 0], len(labelled)).tolist(), strict=True)
        )
        grades[labelled[0]] = 100
        ranking = rng.permutation(60)[: rng.integers(1, 60)].tolist()
        qrels[str(q)] = {str(d): g for d, g in grades.items()}
        runs[str(q)] = {str(d): float(-rank) for rank, d in enumerate(ranking)}
        gains = {d: g / 100 for d, g in grades.items()}
        relevant = {d for d, g in grades.items() if g == 100}
        ours[str(q)] = (
            ndcg(ranking, gains),
            ndcg(ranking, gains, 10),
            recall(ranking, relevant, 10),
        )

    graded = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg", "ndcg_cut.10"}).evaluate(runs)
    exact_only = {q: {d: int(g == 100) for d, g in docs.items()} for q, docs in qrels.items()}
    binary = pytrec_eval.RelevanceEvaluator(exact_only, {"recall.10"}).evaluate(runs)
    for q, (full, at_10, recall_10) in ours.items():
        assert full == pytest.approx(graded[q]["ndcg"])
        assert at_10 == pytest.approx(graded[q]["ndcg_cut_10"])
        assert recall_10 == pytest.approx(binary[q]["recall_10"])


@pytest.mark.parametrize("k", [None, 3])
def test_random_ndcg_is_the_average_over_shuffles(k):
    gains = dict(enumerate([1.0, 1.0, 0.1, 0.01, 0.0, 0.0]))
    rng = np.random.default_rng(0)
    sampled = np.mean([ndcg(rng.permutation(6).tolist(), gains, k) for _ in range(20_000)])
    assert random_ndcg(gains, k) == pytest.approx(sampled, abs=0.005)


def test_recall_and_judged_share():
    assert recall([1, 2, 3], {2, 9}, 3) == 0.5
    assert recall([1, 2, 3], {2, 9}, 1) == 0
    assert math.isnan(recall([1], set(), 1))
    assert judged_share([1, 2, 3, 4], {1: 0.0, 4: 1.0}, 4) == 0.5


def test_ci_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    covered = 0
    for seed in range(300):
        _, low, high = mean_with_ci(rng.exponential(1.0, 200), resamples=300, seed=seed)
        covered += low <= 1.0 <= high
    assert 0.90 <= covered / 300 <= 0.98


def test_ci_ignores_undefined_queries():
    mean, _, _ = mean_with_ci([1.0, float("nan"), 0.0])
    assert mean == 0.5
