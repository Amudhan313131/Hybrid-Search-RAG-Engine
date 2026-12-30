import math

import bm25s
import numpy as np
import pytest

from hybridsearch.bm25 import BM25, top_k
from hybridsearch.inverted_index import build_index


def random_corpus(n_docs=400, seed=0):
    rng = np.random.default_rng(seed)
    return [[f"t{t}" for t in rng.zipf(1.4, rng.integers(1, 60)) % 500] for _ in range(n_docs)]


def make_engine(corpus, **params):
    return BM25(build_index((str(i), tokens) for i, tokens in enumerate(corpus)), **params)


def brute_force(corpus, query, k1, b):
    """BM25 written straight from the formula, with no index."""
    n = len(corpus)
    avg_len = sum(map(len, corpus)) / n
    scores = []
    for doc in corpus:
        score = 0.0
        for term in query:
            df = sum(term in d for d in corpus)
            tf = doc.count(term)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            score += idf * tf / (tf + k1 * (1 - b + b * len(doc) / avg_len))
        scores.append(score)
    return scores


def test_worked_example():
    """Checked by hand; see docs/bm25-trace.md."""
    engine = make_engine(
        [
            ["red", "running", "shoes"],
            ["red", "red", "dress"],
            ["blue", "running", "shoes", "shoes"],
        ]
    )
    hits = engine.search(["red", "shoes"])
    assert [h.doc_id for h in hits] == [0, 1, 2]
    assert [round(h.score, 4) for h in hits] == [0.4455, 0.3023, 0.2781]


@pytest.mark.parametrize(("k1", "b"), [(1.2, 0.75), (0.9, 0.4), (2.0, 0.0), (1.5, 1.0)])
def test_matches_brute_force(k1, b):
    corpus = random_corpus(n_docs=80)
    engine = make_engine(corpus, k1=k1, b=b)
    for query in (["t1"], ["t1", "t7", "t30"], ["t2", "t2"], ["t3", "unseen"]):
        np.testing.assert_allclose(engine.scores(query), brute_force(corpus, query, k1, b))


def test_matches_bm25s():
    """Agree with an independent library, not only with our own reading of the formula."""
    corpus = random_corpus()
    engine = make_engine(corpus, k1=1.2, b=0.75)
    reference = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    reference.index(corpus, show_progress=False)
    rng = np.random.default_rng(1)
    for _ in range(50):
        query = [f"t{t}" for t in rng.choice(np.arange(1, 60), size=3, replace=False)]
        np.testing.assert_allclose(engine.scores(query), reference.get_scores(query), rtol=1e-5)


def test_repeating_a_term_has_diminishing_returns():
    engine = make_engine([["a"] * n + ["x"] * (10 - n) for n in (1, 2, 3)] + [["x"] * 10])
    s1, s2, s3, s0 = engine.scores(["a"])
    assert s0 == 0
    assert s1 < s2 < s3
    assert s3 - s2 < s2 - s1


def test_no_match_returns_nothing():
    assert make_engine([["a"], ["b"]]).search(["z"]) == []
    assert make_engine([["a"], ["b"]]).search([]) == []
    assert make_engine([]).search(["a"]) == []


def test_top_k_breaks_ties_by_doc_id():
    scores = np.array([1.0, 2.0, 1.0, 1.0, 0.0])
    assert [h.doc_id for h in top_k(scores, 3)] == [1, 0, 2]


def test_top_k_agrees_with_full_sort():
    scores = np.random.default_rng(0).integers(0, 50, size=1000).astype(float)
    expected = sorted((d for d in range(1000) if scores[d] > 0), key=lambda d: (-scores[d], d))
    assert [h.doc_id for h in top_k(scores, 100)] == expected[:100]
