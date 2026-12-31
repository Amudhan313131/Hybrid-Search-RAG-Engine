import pytest

from hybridsearch.evaluation.batch import Incomplete, in_parallel
from hybridsearch.rag.llm import LanguageModelError


def test_results_keep_their_order():
    assert in_parallel(lambda n: n * n, [3, 1, 2]) == [9, 1, 4]


def test_a_failed_request_is_never_a_result():
    tried = []

    def work(n):
        tried.append(n)
        if n % 2:
            raise LanguageModelError(f"HTTP 429 for {n}")
        return n

    with pytest.raises(Incomplete, match="2 of 4 requests failed.* HTTP 429 for 1"):
        in_parallel(work, [0, 1, 2, 3])
    assert sorted(tried) == [0, 1, 2, 3]  # the others were asked, so their replies are stored


def test_other_errors_are_not_hidden():
    with pytest.raises(ZeroDivisionError):
        in_parallel(lambda n: 1 / n, [0])
