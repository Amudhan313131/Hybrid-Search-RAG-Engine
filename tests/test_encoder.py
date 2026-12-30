import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("torch", reason="needs `uv sync --extra encoder`")

from hybridsearch import esci  # noqa: E402
from hybridsearch.encoder import EncoderConfig, embed_products, embed_queries  # noqa: E402


class FakeEncoder:
    """Encodes a text as its length, so tests need no model download."""

    dim = 2

    def __init__(self, config=EncoderConfig(), fail_after=None):  # noqa: B008
        self.config = config
        self.calls = 0
        self._fail_after = fail_after

    def encode_passages(self, texts):
        if self.calls == self._fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        return np.array([[len(t), 1] for t in texts], dtype=np.float32)

    encode_queries = encode_passages


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("hybridsearch.encoder._CHUNK", 2)
    rows = [
        {"product_id": str(i), "product_locale": "us", **dict.fromkeys(esci.TEXT_FIELDS)}
        | {"product_title": "x" * (i + 1)}
        for i in range(5)
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / esci.PRODUCTS)
    return tmp_path


def test_interrupted_embedding_resumes_without_losing_or_moving_rows(raw_dir):
    out = raw_dir / "vectors"
    with pytest.raises(KeyboardInterrupt):
        embed_products(raw_dir, out, FakeEncoder(fail_after=1), 5)
    assert json.loads((out / "progress.json").read_text())["done"] == 2

    resumed = FakeEncoder()
    embed_products(raw_dir, out, resumed, 5)
    assert resumed.calls == 2  # the first chunk was not encoded again
    assert np.load(out / "products.npy")[:, 0].tolist() == [1, 2, 3, 4, 5]


def test_vectors_from_another_model_are_not_mixed_in(raw_dir):
    out = raw_dir / "vectors"
    embed_products(raw_dir, out, FakeEncoder(), 5)
    with pytest.raises(RuntimeError, match="other settings"):
        embed_products(raw_dir, out, FakeEncoder(EncoderConfig(model="other")), 5)


def test_query_vectors_are_reused_only_for_the_same_queries(tmp_path):
    encoder = FakeEncoder()
    path = tmp_path / "dev.npz"
    first = embed_queries(["a", "bb"], path, encoder)
    np.testing.assert_array_equal(embed_queries(["a", "bb"], path, encoder), first)
    assert encoder.calls == 1
    assert embed_queries(["ccc"], path, encoder)[0, 0] == 3
