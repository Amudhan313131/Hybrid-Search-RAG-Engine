import re
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from hybridsearch.onnx_models import (
    MAX_PAIR_TOKENS,
    MAX_PASSAGE_TOKENS,
    MAX_QUERY_TOKENS,
    QUERY_PREFIX,
    OnnxPassageEncoder,
    OnnxReranker,
)

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "red", "shoes", "lamp"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A model whose score is the number of real tokens, so expected values are obvious."""
    folder = tmp_path_factory.mktemp("model")
    shape = ["batch", "tokens"]
    names = ("input_ids", "attention_mask", "token_type_ids")
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["axis"], value_ints=[1]),
            helper.make_node("ReduceSum", ["attention_mask", "axis"], ["sum"], keepdims=0),
            helper.make_node("Cast", ["sum"], ["output"], to=TensorProto.FLOAT),
        ],
        "count",
        [helper.make_tensor_value_info(n, TensorProto.INT64, shape) for n in names],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, folder / "model.onnx")

    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        "[CLS] $A [SEP]", "[CLS] $A [SEP] $B:1 [SEP]:1", [("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    return folder


def test_padding_is_masked_and_long_products_are_cut(model_dir):
    scores = OnnxReranker(model_dir, threads=2).score(
        "red shoes", ["lamp", "lamp " * 500, "red lamp"]
    )
    # [CLS] red shoes [SEP] lamp [SEP] is 6 tokens.
    np.testing.assert_array_equal(scores, [6, MAX_PAIR_TOKENS, 7])


def test_scores_come_back_in_input_order_whatever_the_batching(model_dir):
    lengths = np.random.default_rng(0).integers(1, 60, 40)
    passages = ["lamp " * n for n in lengths]
    scores = OnnxReranker(model_dir, threads=3, batch_size=7).score("red", passages)
    np.testing.assert_array_equal(scores, lengths + 4)  # [CLS] red [SEP] ... [SEP]


def test_no_candidates(model_dir):
    assert len(OnnxReranker(model_dir, threads=2).score("red", [])) == 0


def test_settings_match_the_ones_used_in_training():
    """Read as text, because importing these modules needs PyTorch, which CI does not have."""
    source = Path(__file__).parents[1] / "src/hybridsearch"
    encoder = (source / "encoder.py").read_text()
    assert f'query_prefix: str = "{QUERY_PREFIX}"' in encoder
    assert int(re.search(r"max_tokens: int = (\d+)", encoder)[1]) == MAX_QUERY_TOKENS
    reranker = (source / "reranker.py").read_text()
    assert int(re.search(r"^MAX_TOKENS = (\d+)", reranker, re.M)[1]) == MAX_PAIR_TOKENS


def test_passages_are_encoded_alone_and_counted_without_special_tokens(model_dir):
    encoder = OnnxPassageEncoder(model_dir, threads=2)
    lengths = encoder.encode_passages(["red", "red shoes lamp", "red " * 600])
    np.testing.assert_array_equal(lengths, [3, 5, MAX_PASSAGE_TOKENS])  # [CLS] ... [SEP]
    assert encoder.count_tokens("red " * 600) == 600
