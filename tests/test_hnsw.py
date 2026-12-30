from concurrent.futures import ThreadPoolExecutor

import faiss
import numpy as np
import pytest

from hybridsearch.hnsw import HNSW, Graph, _select_neighbours, exact_search


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def data():
    """Clustered vectors, because real embeddings are clustered and uniform noise is not."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(50, 32))
    points = centres[rng.integers(0, 50, 5200)] + 0.6 * rng.normal(size=(5200, 32))
    points = unit(points)
    return points[:5000], points[5000:]


@pytest.fixture(scope="module")
def index(data):
    return HNSW.build(data[0], m=8, ef_construction=100)


def recall(index, vectors, queries, k=10, **kwargs):
    truth = exact_search(vectors, queries, k)
    found = [{h.doc_id for h in index.search(q, k, **kwargs)} for q in queries]
    return np.mean([len(f & set(t.tolist())) / k for f, t in zip(found, truth, strict=True)])


def at_angles(*degrees):
    radians = np.radians(degrees)
    return np.stack([np.cos(radians), np.sin(radians)], axis=1).astype(np.float32)


def test_search_worked_example():
    """Six nodes on a circle, 20 degrees apart. Traced by hand in docs/hnsw-trace.md."""
    graph = Graph(
        vectors=at_angles(0, 20, 40, 60, 80, 100),
        levels=np.array([1, 0, 0, 1, 0, 0], dtype=np.int32),
        links0=np.array([[1, -1], [0, 2], [1, 3], [2, 4], [3, 5], [4, -1]], dtype=np.int32),
        upper_links=np.array([[3, -1], [0, -1]], dtype=np.int32),
        upper_start=np.array([0, 1, 1, 1, 2, 2], dtype=np.int64),
    )
    index = HNSW(graph, entry=0, m=2, ef_construction=2)
    hits = index.search(at_angles(75)[0], k=2, ef=2)
    assert [h.doc_id for h in hits] == [4, 3]
    assert index.distances_computed == 5


def test_exact_search_matches_faiss(data):
    vectors, queries = data
    flat = faiss.IndexFlatIP(vectors.shape[1])
    flat.add(vectors)
    np.testing.assert_array_equal(exact_search(vectors, queries, 10), flat.search(queries, 10)[1])


def test_recall_is_high_and_grows_with_ef(data, index):
    low, high = recall(index, *data, ef=10), recall(index, *data, ef=200)
    assert low < high
    assert high > 0.99


def test_recall_is_close_to_faiss_with_the_same_settings(data, index):
    vectors, queries = data
    reference = faiss.IndexHNSWFlat(vectors.shape[1], 8, faiss.METRIC_INNER_PRODUCT)
    reference.hnsw.efConstruction = 100
    reference.add(vectors)
    reference.hnsw.efSearch = 40
    truth = exact_search(vectors, queries, 10)
    found = reference.search(queries, 10)[1]
    theirs = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)])
    assert recall(index, vectors, queries, ef=40) > theirs - 0.02


def test_search_looks_at_a_small_part_of_the_index(data, index):
    vectors, queries = data
    before = index.distances_computed
    for q in queries:
        index.search(q, 10, ef=40)
    assert (index.distances_computed - before) / len(queries) < 0.2 * len(vectors)


def test_graph_is_well_formed(data, index):
    graph, n = index.graph, len(data[0])
    layers = [graph.links0]
    for layer in range(1, graph.levels.max() + 1):
        members = np.flatnonzero(graph.levels >= layer)
        rows = graph.upper_links[graph.upper_start[members] + layer - 1]
        linked = rows[rows >= 0]
        assert (graph.levels[linked] >= layer).all()  # links stay inside the layer
        layers.append(rows)
    for node, row in enumerate(graph.links0):
        links = row[row >= 0]
        assert node not in links
        assert len(set(links.tolist())) == len(links)
        assert (row[len(links) :] == -1).all()  # unused slots are all at the end
    assert graph.links0.max() < n
    # About 1/m of the nodes reach layer 1.
    assert (graph.levels >= 1).mean() == pytest.approx(1 / 8, abs=0.02)


def test_neighbour_selection_skips_what_a_chosen_neighbour_covers():
    """Around node 0: 1 and 2 are close together, 3 is farther but the other way.

    Traced by hand in docs/hnsw-trace.md.
    """
    vectors = at_angles(0, 10, 14, -20)
    graph = HNSW.build(vectors, m=2).graph
    candidates = [(np.float32(1 - vectors[0] @ vectors[i]), np.int32(i)) for i in (1, 2, 3)]
    assert [node for _, node in _select_neighbours.py_func(graph, candidates, 2)] == [1, 3]


def test_build_is_repeatable(data, index):
    again = HNSW.build(data[0], m=8, ef_construction=100)
    np.testing.assert_array_equal(again.graph.links0, index.graph.links0)


def test_building_in_several_batches_changes_nothing(data, index, monkeypatch):
    monkeypatch.setattr("hybridsearch.hnsw._BATCH", 700)
    reports = []
    batched = HNSW.build(data[0], m=8, ef_construction=100, progress=reports.append)
    np.testing.assert_array_equal(batched.graph.links0, index.graph.links0)
    assert reports == [701, 1401, 2101, 2801, 3501, 4201, 4901, 5000]


def test_save_and_load(data, index, tmp_path):
    vectors, queries = data
    index.save(tmp_path)
    loaded = HNSW.load(tmp_path, vectors)
    assert loaded.search(queries[0]) == index.search(queries[0])
    with pytest.raises(ValueError, match="nodes"):
        HNSW.load(tmp_path, vectors[:-1])


def test_tiny_indexes():
    one = unit([[1, 0]])
    assert [h.doc_id for h in HNSW.build(one).search(one[0], 5)] == [0]
    with pytest.raises(ValueError, match="no vectors"):
        HNSW.build(one[:0])


def test_small_groups_of_identical_vectors_are_all_found():
    """Some products have the same text, so the same vector. Large groups are a known limit.

    See decision 15 in docs/DECISIONS.md: with 30 or more copies, FAISS misses some too.
    """
    rng = np.random.default_rng(0)
    vectors = unit(np.repeat(rng.normal(size=(500, 16)), 5, axis=0))
    index = HNSW.build(vectors, m=8, ef_construction=100)
    for group in range(500):
        found = {h.doc_id for h in index.search(vectors[group * 5], 5, ef=100)}
        assert found == set(range(group * 5, group * 5 + 5))


def test_parallel_searches_do_not_disturb_each_other(data, index):
    queries = np.repeat(data[1], 10, axis=0)
    alone = [index.search(q) for q in queries]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(index.search, queries)) == alone
