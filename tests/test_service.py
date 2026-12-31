"""The pipeline, its download and its API, on six products with stand-in models."""

import hashlib
import json
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from hybridsearch import bundle, esci
from hybridsearch.api import create_app
from hybridsearch.catalogue import Catalogue, build_catalogue
from hybridsearch.hnsw import HNSW
from hybridsearch.hybrid import HybridConfig, HybridSearch
from hybridsearch.product_search import IndexConfig, ProductSearch, build_product_index
from hybridsearch.rag.answer import Answer, Citation
from hybridsearch.rag.llm import LanguageModelError, Reply

PRODUCTS = [
    ("P0", "red running shoes", "Nike", "Red"),
    ("P1", "blue running shoes", "Nike", None),
    ("P2", "desk lamp", None, "Black"),
    ("P3", "usb c cable", "Anker", "Black"),
    ("P4", "sneakers", "Puma", "Red"),
    ("P5", "floor lamp", None, None),
]
# Two made-up dimensions: footwear and lighting.
VECTORS = np.array([[1, 0], [0.98, 0.2], [0, 1], [0.6, 0.8], [0.99, 0.1], [0.1, 0.99]])


class FakeEncoder:
    def encode_query(self, query):
        return np.array([0, 1] if "lamp" in query else [1, 0], dtype=np.float32)


class FakeReranker:
    """Likes products that mention Puma."""

    def score(self, query, passages):
        return np.array([float("Puma" in p) for p in passages])


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    folder = tmp_path_factory.mktemp("service")
    ids, titles, brands, colors = zip(*PRODUCTS, strict=True)
    empty = [None] * len(ids)
    table = {
        "product_id": [*ids, "X"],
        "product_locale": ["us"] * len(ids) + ["es"],
        "product_title": [*titles, "zapatos"],
        "product_brand": [*brands, None],
        "product_color": [*colors, None],
        "product_bullet_point": [*empty, None],
        "product_description": [*empty, None],
    }
    text = pa.schema([(name, pa.string()) for name in table])
    pq.write_table(pa.table(table, schema=text), folder / esci.PRODUCTS)
    build_catalogue(folder / esci.PRODUCTS, folder / "products.arrow")
    config = HybridConfig()
    build_product_index(folder, folder / "bm25", IndexConfig(fields=esci.TEXT_FIELDS))
    vectors = (VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True)).astype(np.float32)
    return HybridSearch(
        ProductSearch.load(folder / "bm25", config.bm25),
        HNSW.build(vectors, m=4),
        Catalogue(folder / "products.arrow"),
        FakeEncoder(),
        FakeReranker(),
        config,
    )


def test_defaults_match_the_tuning_results():
    results = Path(__file__).parents[1] / "benchmarks/results/hybrid_tuning.json"
    tuning = json.loads(results.read_text())
    config = HybridConfig()
    # "long" is the index with descriptions, with k1 = 0.4 and b = 1 (benchmarks/hybrid_common.py)
    assert tuning["best_fusion"] == {
        "index": "long",
        "method": "score",
        "weight": config.bm25_weight,
    }
    assert (config.bm25.k1, config.bm25.b) == (0.4, 1.0)
    best = tuning["best_reranking"]
    assert best == {"depth": config.rerank_depth, "weight": config.rerank_weight}


def test_catalogue_gives_the_text_that_was_indexed(engine, tmp_path):
    entries = engine.catalogue.get([4, 0, 5])
    assert [e.product_id for e in entries] == ["P4", "P0", "P5"]
    assert [e.text for e in entries] == [
        "sneakers \n Puma \n Red",
        "red running shoes \n Nike \n Red",
        "floor lamp",
    ]


def test_vector_search_adds_products_that_share_no_word_and_reranking_moves_them(engine):
    without, _ = engine.search("running shoes", rerank=False)
    with_reranker, took = engine.search("running shoes")
    assert {e.product_id for e in without[:2]} == {"P0", "P1"}
    assert without[2].product_id == "P4"  # "sneakers" matches by meaning only
    assert with_reranker[0].product_id == "P4"
    assert set(took) == {"encode", "bm25", "hnsw", "fuse", "rerank"}


def test_parts_of_different_sizes_are_refused(engine):
    other = HNSW.build(np.eye(3, dtype=np.float32))
    with pytest.raises(ValueError, match="different numbers"):
        HybridSearch(engine._lexical, other, engine.catalogue, FakeEncoder(), FakeReranker())


def test_api(engine):
    with TestClient(create_app(lambda: engine, parallel=2)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        body = client.get("/search", params={"q": "  running shoes ", "k": 2}).json()
        assert body["query"] == "running shoes"
        assert [r["rank"] for r in body["results"]] == [1, 2]
        assert body["results"][0] == {
            "rank": 1,
            "product_id": "P4",
            "title": "sneakers",
            "brand": "Puma",
            "color": "Red",
        }
        assert body["took_ms"]["total"] >= 0
        plain = client.get("/search", params={"q": "running shoes", "rerank": False}).json()
        assert "rerank" not in plain["took_ms"]
        for bad in ({}, {"q": "   "}, {"q": "x" * 301}, {"q": "x", "k": 0}, {"q": "x", "k": 101}):
            assert client.get("/search", params=bad).status_code == 422


def test_api_refuses_requests_when_the_line_is_full(engine):
    release, started = threading.Event(), threading.Event()

    class Slow:
        def search(self, query, *args):
            if query == "slow":
                started.set()
                assert release.wait(10)
            return engine.search(query, *args)

    app = create_app(Slow, parallel=1, max_waiting=1)
    with TestClient(app) as client, ThreadPoolExecutor(2) as pool:
        running = pool.submit(client.get, "/search?q=slow")
        assert started.wait(10)
        waiting = pool.submit(client.get, "/search?q=lamp")
        while app.state.limiter.statistics().tasks_waiting < 1:
            pass
        refused = client.get("/search?q=lamp")
        release.set()
        assert refused.status_code == 503
        assert refused.headers["Retry-After"] == "1"
        assert running.result().status_code == waiting.result().status_code == 200


class FakeAnswerer:
    model_name = "fake"

    def sources(self, question):
        return []

    def answer(self, question, sources):
        if question == "broken":
            raise LanguageModelError("overloaded")
        if question == "unknown":
            return Answer(None, "nothing found", [], 0, "", [], None)
        cited = [Citation("3M_2018_10K", 59, "Purchases | (1,577)")]
        return Answer("$1,577 million", None, cited, 0, "", [], Reply({}, 10, 1, 0.002, 0.5))


def test_ask(engine):
    app = create_app(lambda: engine, parallel=2, load_answerer=FakeAnswerer)
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": " How much? "}).json()
        took = body.pop("took_ms")
        assert body == {
            "question": "How much?",
            "answer": "$1,577 million",
            "reason": None,
            "citations": [{"filing": "3M_2018_10K", "page": 60, "quote": "Purchases | (1,577)"}],
            "model": "fake",
            "cost_usd": 0.002,
        }
        assert set(took) == {"search", "answer", "total"}
        unknown = client.post("/ask", json={"question": "unknown"}).json()
        assert (unknown["answer"], unknown["reason"]) == (None, "nothing found")
        assert client.post("/ask", json={"question": "broken"}).status_code == 502
        for bad in ({}, {"question": "  "}, {"question": "x" * 1001}):
            assert client.post("/ask", json=bad).status_code == 422


def test_ask_without_a_language_model(engine):
    with TestClient(create_app(lambda: engine, parallel=2)) as client:
        refused = client.post("/ask", json={"question": "How much?"})
        assert refused.status_code == 503 and "ANTHROPIC_API_KEY" in refused.text
        assert client.get("/search?q=lamp").status_code == 200


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A two-file release in a local folder."""
    source = tmp_path / "release"
    source.mkdir()
    np.save(tmp_path / "half.npy", VECTORS.astype(np.float16))
    contents = {
        "bm25/config.json": b"{}",
        "products.arrow": b"products",
        bundle.VECTORS: (tmp_path / "half.npy").read_bytes(),
    }
    files = []
    for path, content in contents.items():
        packed = pa.compress(content, codec="zstd", asbytes=True)
        asset = path.replace("/", ".") + ".zst"
        pieces = {f"{asset}.1": packed[:9], f"{asset}.2": packed[9:]}
        if path == "products.arrow":  # one file small enough not to be split
            pieces = {asset: packed}
        parts = []
        for asset, data in pieces.items():
            (source / asset).write_bytes(data)
            sha256 = hashlib.sha256(data).hexdigest()
            parts.append({"asset": asset, "bytes": len(data), "sha256": sha256})
        files.append({"path": path, "parts": parts})
    manifest = tmp_path / "bundle.json"
    manifest.write_text(json.dumps({"version": "v1", "files": files}))
    monkeypatch.setattr(bundle, "MANIFEST", manifest)
    return source


def test_fetch_restores_the_files_once(release, tmp_path):
    folder = bundle.fetch(tmp_path / "data", release.as_uri())
    assert (folder / "bm25/config.json").read_bytes() == b"{}"
    vectors = np.load(folder / bundle.VECTORS)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, VECTORS, atol=1e-3)
    names = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert names == {"bm25/config.json", "products.arrow", bundle.VECTORS}  # no parts left behind
    for asset in release.iterdir():
        asset.unlink()
    assert bundle.fetch(tmp_path / "data", release.as_uri()) == folder  # nothing downloaded


def test_fetch_rejects_a_damaged_file(release, tmp_path):
    (release / "bm25.config.json.zst.2").write_bytes(b"not the right file")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        bundle.fetch(tmp_path / "data", release.as_uri())
    assert not (tmp_path / "data/v1/bm25/config.json").exists()


def test_an_interrupted_fetch_continues_with_the_missing_part(release, tmp_path):
    missing = release / "bm25.config.json.zst.2"
    content = missing.read_bytes()
    missing.unlink()
    with pytest.raises(OSError):
        bundle.fetch(tmp_path / "data", release.as_uri())
    missing.write_bytes(content)
    (release / "bm25.config.json.zst.1").unlink()  # already downloaded, so not needed again
    folder = bundle.fetch(tmp_path / "data", release.as_uri())
    assert (folder / "bm25/config.json").read_bytes() == b"{}"


def test_a_tar_file_becomes_a_folder(tmp_path):
    (tmp_path / "3M.npz").write_bytes(b"a segment")
    with tarfile.open(tmp_path / "index.tar", "w") as tar:
        tar.add(tmp_path / "3M.npz", "3M.npz")
    packed = pa.compress((tmp_path / "index.tar").read_bytes(), codec="zstd", asbytes=True)
    (tmp_path / "index.tar.zst").write_bytes(packed)
    sha256 = hashlib.sha256(packed).hexdigest()
    part = {"asset": "index.tar.zst", "bytes": len(packed), "sha256": sha256}
    manifest = tmp_path / "filings.json"
    files = [{"path": "index.tar", "parts": [part]}]
    manifest.write_text(json.dumps({"version": "filings-v1", "files": files}))
    for _ in range(2):  # the second time from disk, without the release
        folder = bundle.fetch(tmp_path / "data", tmp_path.as_uri(), manifest_file=manifest)
        assert (folder / "index/3M.npz").read_bytes() == b"a segment"
        assert [p.name for p in folder.iterdir()] == ["index"]
        (tmp_path / "index.tar.zst").unlink(missing_ok=True)


def test_fetch_can_be_limited_to_one_folder(release, tmp_path):
    folder = bundle.fetch(tmp_path / "data", release.as_uri(), only="bm25/")
    assert [p.name for p in folder.rglob("*") if p.is_file()] == ["config.json"]
