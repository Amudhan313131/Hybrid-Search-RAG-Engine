import numpy as np
import pytest

from hybridsearch.evaluation.pages import mean_with_ci, measure
from hybridsearch.rag.financebench import Evidence, Question


def question(doc_id="A", pages=(3,)):
    evidence = tuple(Evidence(doc_id, page, "", "") for page in pages)
    return Question("q", "", "", doc_id, evidence)


def test_recall_counts_evidence_pages_and_mrr_the_first_one():
    ranking = [("B", 3), ("A", 3), ("A", 9), ("A", 1), ("A", 5)]
    scores = measure(ranking, question(pages=(3, 5)))
    assert scores == {
        "recall@1": 0.0,  # the right page number in the wrong filing does not count
        "recall@3": 0.5,
        "recall@5": 1.0,
        "recall@10": 1.0,
        "recall@20": 1.0,
        "mrr": 0.5,
    }


def test_a_page_cited_twice_counts_once():
    assert measure([("A", 3)], question(pages=(3, 3)))["recall@1"] == 1.0


def test_nothing_found_scores_zero():
    assert set(measure([], question()).values()) == {0.0}


def test_interval_is_wider_when_questions_share_documents():
    """100 questions about 10 documents, all right or all wrong per document, carry about as
    much information as 10 questions."""
    values = np.repeat([0.0, 1.0] * 5, 10)
    grouped = [question(doc_id=str(i // 10)) for i in range(100)]
    separate = [question(doc_id=str(i)) for i in range(100)]
    mean, low, high = mean_with_ci(values, grouped)
    _, low_separate, high_separate = mean_with_ci(values, separate)
    assert mean == 0.5
    # Standard errors: 0.5 / sqrt(10) = 0.158 and 0.5 / sqrt(100) = 0.05, times 2 x 1.96.
    assert high - low == pytest.approx(0.62, abs=0.05)
    assert high_separate - low_separate == pytest.approx(0.196, abs=0.03)
