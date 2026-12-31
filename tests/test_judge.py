import math

import pytest

from hybridsearch.evaluation.cached_model import BudgetExceeded, CachedModel
from hybridsearch.evaluation.judge import agreement, is_correct, is_faithful
from hybridsearch.rag.answer import Answer, Citation, Source
from hybridsearch.rag.llm import Reply


class FakeModel:
    name = "fake"

    def __init__(self, data):
        self.data, self.prompts = data, []

    def reply(self, system, prompt, schema):
        self.prompts.append(prompt)
        return Reply(self.data, 100, 10, 0.4, 0.5)


def test_agreement_by_hand():
    # Agree on 7 of 10. The judge says yes 7 times and the person 6, so luck alone would give
    # 0.7 x 0.6 + 0.3 x 0.4 = 0.54, and kappa is (0.7 - 0.54) / 0.46.
    judge = [True] * 5 + [False] * 2 + [True] * 2 + [False]
    person = [True] * 5 + [False] * 2 + [False] * 2 + [True]
    result = agreement(judge, person)
    assert result["agreement"] == 0.7 and result["kappa"] == pytest.approx(0.16 / 0.46)
    assert (result["judge_too_kind"], result["judge_too_strict"]) == (2, 1)


def test_agreement_is_undefined_if_everything_has_one_label():
    assert math.isnan(agreement([True] * 3, [True] * 3)["kappa"])
    with pytest.raises(ValueError):
        agreement([], [])


def test_the_faithfulness_judge_only_sees_cited_pages():
    sources = [Source("A", 0, "cited text"), Source("A", 1, "other text")]
    answer = Answer("Yes.", None, [Citation("A", 0, "cited")], 0, "", sources, None)
    model = FakeModel({"statements": [{"supported": True}, {"supported": False}]})
    assert is_faithful(model, "Why?", answer)["faithful"] is False
    assert "cited text" in model.prompts[0] and "other text" not in model.prompts[0]


def test_an_answer_without_statements_is_not_faithful():
    answer = Answer("Yes.", None, [], 0, "", [], None)
    assert is_faithful(FakeModel({"statements": []}), "Why?", answer)["faithful"] is False


def test_replies_are_paid_for_once(tmp_path):
    model = FakeModel({"correct": True})
    for _ in range(2):  # the second round reads the folder again
        cached = CachedModel(model, tmp_path, budget_usd=1)
        assert is_correct(cached, "Why?", "Because.", "Because!") == {"correct": True}
        assert cached.spent_usd == 0.4
    assert len(model.prompts) == 1
    is_correct(cached, "Why?", "Because.", "No idea")
    assert len(model.prompts) == 2


def test_the_budget_counts_earlier_runs(tmp_path):
    model = FakeModel({})
    for prompt in "abc":  # 0.4 each, so the third passes the limit of 1 and no fourth starts
        CachedModel(model, tmp_path, 1).reply("", prompt, {})
    with pytest.raises(BudgetExceeded):
        CachedModel(model, tmp_path, 1).reply("", "d", {})
    assert CachedModel(model, tmp_path, 1).reply("", "a", {}).cost_usd == 0.4  # still readable
    assert len(model.prompts) == 3
