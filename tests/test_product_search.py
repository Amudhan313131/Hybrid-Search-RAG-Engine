import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hybridsearch import esci
from hybridsearch.evaluation.product_queries import (
    GAINS,
    Query,
    evaluate,
    evaluate_query,
    load_queries,
    measure,
    rerank,
    worker_pool,
)
from hybridsearch.product_search import (
    IndexConfig,
    ProductSearch,
    QueryConfig,
    build_product_index,
)

TITLES = {"P1": "red running shoes", "P2": "red dress", "P3": "blue shoe", "P4": "the lamp"}


@pytest.fixture
def raw_dir(tmp_path):
    products = [
        {
            "product_id": p,
            "product_locale": "us",
            **dict.fromkeys(esci.TEXT_FIELDS),
            "product_title": t,
        }
        for p, t in TITLES.items()
    ]
    pq.write_table(pa.Table.from_pylist(products), tmp_path / esci.PRODUCTS)
    base = {"product_locale": "us", "small_version": 1, "split": "test"}
    labels = [
        (7, "red shoes", "P1", "E"),
        (7, "red shoes", "P2", "I"),
        (7, "red shoes", "P3", "S"),
        (3, "lamp", "P4", "E"),
    ]
    examples = [
        base | {"query_id": q, "query": text, "product_id": p, "esci_label": label}
        for q, text, p, label in labels
    ]
    pq.write_table(pa.Table.from_pylist(examples), tmp_path / esci.EXAMPLES)
    return tmp_path


def make_engine(raw_dir, stem=False, k1=1.2, b=0.75, drop_stop_words=False):
    index_dir = raw_dir / f"index-{stem}"
    build_product_index(raw_dir, index_dir, IndexConfig(stem=stem))
    return ProductSearch.load(index_dir, QueryConfig(k1, b, drop_stop_words))


def test_queries_are_stemmed_only_when_the_index_is(raw_dir):
    plain, stemmed = make_engine(raw_dir), make_engine(raw_dir, stem=True)
    assert set(plain.product_ids(plain.search("shoes"))) == {"P1"}
    assert set(stemmed.product_ids(stemmed.search("shoes"))) == {"P1", "P3"}


def test_stop_words_are_dropped_unless_nothing_else_is_left(raw_dir):
    engine = make_engine(raw_dir, drop_stop_words=True)
    assert engine.query_terms("the red and blue") == ["red", "blue"]
    assert engine.query_terms("The The") == ["the", "the"]


def test_both_protocols_on_a_tiny_catalogue(raw_dir):
    engine = make_engine(raw_dir)
    lamp, red_shoes = load_queries(raw_dir, "test", engine.index.external_ids)
    assert (lamp.query_id, red_shoes.query_id) == (3, 7)
    assert red_shoes.gains() == {0: GAINS["E"], 1: GAINS["I"], 2: GAINS["S"]}

    # BM25 ranks P1, then P2 ("red"). P3 ("shoe") scores 0: last in re-ranking, never retrieved.
    result = evaluate_query(engine, red_shoes)
    ideal = 1 + 0.1 / np.log2(3)
    assert result["rerank_ndcg"] == pytest.approx((1 + 0.1 / np.log2(4)) / ideal)
    assert result["retrieval_ndcg@10"] == pytest.approx(1 / ideal)
    assert result["recall@10"] == 1
    assert result["judged@10"] == 0.2


def test_condensed_ndcg_skips_unlabelled_results():
    query = Query(1, "", {5: "E", 6: "S"})
    result = measure(query, np.zeros(2), [9, 5, 8, 6])
    assert result["condensed_ndcg@10"] == 1
    assert result["retrieval_ndcg@10"] < 1


def test_parallel_evaluation_matches_one_process(raw_dir):
    engine = make_engine(raw_dir)
    queries = load_queries(raw_dir, "test", engine.index.external_ids)
    with worker_pool(2) as pool:
        [metrics] = evaluate(
            pool, raw_dir / "index-False", False, [QueryConfig(1.2, 0.75, False)], queries, chunk=1
        )
    expected = [evaluate_query(engine, q) for q in queries]
    for name, values in metrics.items():
        np.testing.assert_allclose(values, [row[name] for row in expected])


def test_rerank_sorts_by_score_and_breaks_ties_at_random():
    scores = np.array([1.0, 0.0, 3.0, 0.0])
    rankings = [rerank(Query(q, "", dict.fromkeys(range(4), "E")), scores) for q in range(200)]
    assert all(r[:2] == [2, 0] for r in rankings)
    assert 70 < sum(r[2] == 1 for r in rankings) < 130
    assert rankings[5] == rerank(Query(5, "", dict.fromkeys(range(4), "E")), scores)


def test_defaults_are_the_tuned_settings():
    results = Path(__file__).parents[1] / "benchmarks/results/bm25_tuning.json"
    best = json.loads(results.read_text())["best"]
    assert best == {
        "fields": "title+brand+color",
        "stem": IndexConfig().stem,
        "k1": QueryConfig().k1,
        "b": QueryConfig().b,
    }
    assert IndexConfig().fields == ("product_title", "product_brand", "product_color")
