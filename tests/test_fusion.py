import pytest

from hybridsearch.bm25 import Hit
from hybridsearch.fusion import fuse_ranks, fuse_scores, rerank_top

BM25 = [Hit(1, 12.0), Hit(2, 9.0), Hit(3, 2.0)]
VECTORS = [Hit(2, 0.80), Hit(4, 0.78), Hit(1, 0.70)]


def test_rank_fusion_worked_example():
    """Traced by hand in docs/fusion-trace.md."""
    fused = fuse_ranks([BM25, VECTORS], [1, 1], c=60)
    assert [h.doc_id for h in fused] == [2, 1, 4, 3]
    assert [round(h.score, 5) for h in fused] == [0.03252, 0.03227, 0.01613, 0.01587]


def test_score_fusion_worked_example():
    fused = fuse_scores([BM25, VECTORS], [0.5, 0.5])
    assert [h.doc_id for h in fused] == [2, 1, 4, 3]
    assert [h.score for h in fused] == pytest.approx([0.85, 0.5, 0.4, 0.0])


@pytest.mark.parametrize("fuse", [fuse_ranks, fuse_scores])
def test_zero_weight_leaves_the_other_list_in_charge(fuse):
    fused = fuse([BM25, VECTORS], [1, 0])
    assert [h.doc_id for h in fused][:2] == [1, 2]


@pytest.mark.parametrize("fuse", [fuse_ranks, fuse_scores])
def test_one_empty_list_is_harmless(fuse):
    assert [h.doc_id for h in fuse([BM25, []], [1, 1])] == [1, 2, 3]
    assert fuse([[], []], [1, 1]) == []


def test_score_fusion_handles_a_list_with_equal_scores():
    assert [h.score for h in fuse_scores([[Hit(5, 3.0), Hit(1, 3.0)]], [1])] == [1.0, 1.0]


def test_rerank_blends_with_the_earlier_score_and_keeps_the_tail():
    hits = [Hit(1, 1.0), Hit(2, 0.9), Hit(3, 0.0), Hit(4, -1.0)]
    scores = {1: -5.0, 2: 4.0, 3: 5.0}  # product 4 is below the cut, so it has no score
    assert rerank_top(hits, scores, depth=3, weight=1.0) == [3, 2, 1, 4]
    assert rerank_top(hits, scores, depth=3, weight=0.0) == [1, 2, 3, 4]
    assert rerank_top(hits, scores, depth=3, weight=0.5) == [2, 1, 3, 4]
