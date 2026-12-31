import numpy as np
import pytest

from hybridsearch.inverted_index import InvertedIndex, build_index, merge

DOCS = [
    ("A", ["red", "running", "shoes"]),
    ("B", ["red", "red", "dress"]),
    ("C", ["blue", "running", "shoes", "shoes"]),
]


def as_pairs(index, term):
    docs, tfs = index.postings(term)
    return list(zip(docs.tolist(), tfs.tolist(), strict=True))


def test_postings_hold_doc_ids_and_term_frequencies():
    index = build_index(DOCS)
    assert as_pairs(index, "red") == [(0, 1), (1, 2)]
    assert as_pairs(index, "shoes") == [(0, 1), (2, 2)]
    assert as_pairs(index, "blue") == [(2, 1)]
    assert as_pairs(index, "missing") == []
    assert index.doc_lens.tolist() == [3, 3, 4]
    assert index.external_ids == ["A", "B", "C"]


def test_index_is_lossless_on_random_documents():
    """Inverting the index back must give exactly the token counts that went in."""
    rng = np.random.default_rng(0)
    docs = [(str(i), [f"t{t}" for t in rng.zipf(1.5, rng.integers(0, 40))]) for i in range(300)]
    index = build_index(docs)

    rebuilt = [{} for _ in docs]
    for term in index.vocab:
        doc_ids, tfs = index.postings(term)
        assert (np.diff(doc_ids) > 0).all()  # ascending, no duplicates
        for d, tf in zip(doc_ids, tfs, strict=True):
            rebuilt[d][term] = int(tf)
    assert rebuilt == [{t: tokens.count(t) for t in tokens} for _, tokens in docs]


def test_save_and_load_round_trip(tmp_path):
    index = build_index(DOCS)
    index.save(tmp_path)
    loaded = InvertedIndex.load(tmp_path)
    assert loaded.vocab == index.vocab
    assert loaded.external_ids == index.external_ids
    for name in ("offsets", "doc_ids", "tfs", "doc_lens"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(index, name))


def test_empty_corpus():
    index = build_index([])
    assert index.n_docs == 0
    assert as_pairs(index, "red") == []


def test_term_frequency_overflow_is_an_error_not_a_wraparound():
    with pytest.raises(ValueError, match="uint16"):
        build_index([("A", ["spam"] * 70_000)])


def test_merging_parts_equals_building_once():
    rng = np.random.default_rng(0)
    docs = [(str(i), [f"t{t}" for t in rng.zipf(1.5, rng.integers(0, 20))]) for i in range(200)]
    whole = build_index(docs)
    merged = merge([build_index(docs[a:b]) for a, b in [(0, 50), (50, 51), (51, 51), (51, 200)]])
    assert merged.vocab == whole.vocab
    assert merged.external_ids == whole.external_ids
    for name in ("offsets", "doc_ids", "tfs", "doc_lens"):
        np.testing.assert_array_equal(getattr(merged, name), getattr(whole, name))
        assert getattr(merged, name).dtype == getattr(whole, name).dtype
