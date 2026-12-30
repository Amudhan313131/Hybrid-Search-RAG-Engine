import numpy as np
import pytest

pytest.importorskip("torch", reason="needs `uv sync --extra encoder`")

import torch  # noqa: E402
from transformers import (  # noqa: E402
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
)

from hybridsearch.reranker import MAX_TOKENS, Reranker, encode_pairs  # noqa: E402

WORDS = ["red", "blue", "shoes", "lamp", "usb", "cable"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A tiny model with random weights, so tests need no download."""
    folder = tmp_path_factory.mktemp("model")
    (folder / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS]))
    BertTokenizerFast(str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=10,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_labels=1,
        initializer_range=1.0,  # the default gives nearly the same score to every pair
    )
    BertForSequenceClassification(config).save_pretrained(folder)
    return folder


def test_scores_come_back_in_input_order_whatever_the_batching(model_dir):
    """Pairs are sorted by length for speed, which must not mix up whose score is whose."""
    reranker = Reranker(model_dir)
    rng = np.random.default_rng(0)
    passages = [" ".join(rng.choice(WORDS, rng.integers(1, 30))) for _ in range(40)]
    queries = [str(rng.choice(WORDS)) for _ in range(40)]
    alone = [reranker.score(q, [p])[0] for q, p in zip(queries, passages, strict=True)]
    np.testing.assert_allclose(
        reranker.score_pairs(queries, passages, batch_size=7), alone, atol=1e-5
    )
    assert np.std(alone) > 1e-3  # the test means nothing if every score is the same


def test_long_products_are_cut_and_the_query_is_kept(model_dir):
    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    [pair] = encode_pairs(tokenizer, ["usb cable"], ["lamp " * 500])
    assert len(pair["input_ids"]) == MAX_TOKENS
    assert tokenizer.decode(pair["input_ids"][:4]) == "[CLS] usb cable [SEP]"


def test_no_candidates(model_dir):
    assert len(Reranker(model_dir).score("usb", [])) == 0
