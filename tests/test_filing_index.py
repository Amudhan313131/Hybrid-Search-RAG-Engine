import hashlib
import random

import numpy as np
import pytest
from make_pdf import lines, write_pdf

pytest.importorskip("pypdfium2")

from hybridsearch.bm25 import BM25  # noqa: E402
from hybridsearch.inverted_index import build_index  # noqa: E402
from hybridsearch.rag.filing_index import FilingConfig, FilingIndex, title_of  # noqa: E402
from hybridsearch.rag.terms import filing_terms  # noqa: E402

WORDS = "cash debt revenue income tax equity lease goodwill dividend margin".split()
QUERIES = ["cash", "net income tax", "lease lease debt", "goodwill margin 3M", "nothing here"]


class FakeEncoder:
    """Random vectors that depend only on the text, and a record of what was encoded."""

    name = "fake"
    max_tokens = 512

    def __init__(self):
        self.encoded: list[str] = []

    def count_tokens(self, text):
        return len(text.split())

    def encode_passages(self, texts):
        self.encoded += texts
        return np.array([self.encode_query(text) for text in texts], dtype=np.float32)

    def encode_query(self, query):
        seed = int.from_bytes(hashlib.sha256(query.encode()).digest()[:8])
        vector = np.random.default_rng(seed).normal(size=16)
        return (vector / np.linalg.norm(vector)).astype(np.float32)


@pytest.fixture
def pdfs(tmp_path):
    (tmp_path / "pdfs").mkdir()
    return tmp_path / "pdfs"


def write(pdfs, doc_id, seed):
    rng = random.Random(seed)
    pages = [
        lines(*(" ".join(rng.choices(WORDS, k=8)) + "." for _ in range(rng.randint(1, 15))))
        for _ in range(rng.randint(1, 4))
    ]
    return write_pdf(pdfs / f"{doc_id}.pdf", pages)


def open_index(folder, encoder=None, chunk_tokens=30):
    return FilingIndex(folder, encoder or FakeEncoder(), FilingConfig(chunk_tokens=chunk_tokens))


def results(index):
    """Everything a search returns, scores included, for exact comparison."""
    return [
        search(query, k)
        for query in QUERIES
        for search in (index.search_bm25, index.search_vectors)
        for k in (3, 1000)
    ]


@pytest.mark.parametrize("seed", range(5))
def test_any_history_of_changes_equals_a_full_rebuild(tmp_path, pdfs, seed):
    rng = random.Random(seed)
    index = open_index(tmp_path / "changed")
    for step in range(25):
        doc_id = f"{rng.choice('ABCDEFG')}_2018_10K"
        path = pdfs / f"{doc_id}.pdf"
        if path.exists() and rng.random() < 0.4:
            path.unlink()
            index.remove(doc_id)
        else:
            index.add(write(pdfs, doc_id, seed=100 * seed + step))

    rebuilt = open_index(tmp_path / "rebuilt")
    rebuilt.sync(pdfs)
    assert results(index) == results(rebuilt)
    assert results(open_index(tmp_path / "changed")) == results(rebuilt)  # read back from disk


def test_scores_equal_one_big_index(tmp_path, pdfs):
    for n in range(6):
        write(pdfs, f"{n}_2018_10K", seed=n)
    index = open_index(tmp_path / "index")
    index.sync(pdfs)
    texts = [f"{title_of(s.doc_id)}\n{c.text}" for s in index.segments for c in s.chunks]
    big = BM25(build_index((str(i), filing_terms(t)) for i, t in enumerate(texts)), 0.6, 1.0)
    for query in QUERIES:
        expected = big.search(filing_terms(query), 1000)
        found = index.search_bm25(query, 1000)
        assert [p.score for p in found] == [h.score for h in expected]
        assert [f"{title_of(p.doc_id)}\n{p.text}" for p in found] == [
            texts[h.doc_id] for h in expected
        ]


def test_sync_only_touches_what_changed(tmp_path, pdfs):
    for name in "ABC":
        write(pdfs, name, seed=ord(name))
    index = open_index(tmp_path / "index")
    index.sync(pdfs)
    write(pdfs, "B", seed=1)
    write(pdfs, "D", seed=2)
    (pdfs / "C.pdf").unlink()
    actions = {}
    index.sync(pdfs, actions.__setitem__)
    assert actions == {"A": "unchanged", "B": "updated", "C": "removed", "D": "added"}


def test_an_update_only_encodes_chunks_that_changed(tmp_path, pdfs):
    encoder = FakeEncoder()
    index = open_index(tmp_path / "index", encoder)
    page = lines("cash and debt.")
    index.add(write_pdf(pdfs / "A.pdf", [page, lines("old revenue.")]))
    encoder.encoded.clear()
    index.add(write_pdf(pdfs / "A.pdf", [page, lines("new revenue.")]))
    assert encoder.encoded == ["A\nnew revenue."]


def test_new_settings_rebuild_the_segment(tmp_path, pdfs):
    pdf = write(pdfs, "A", seed=0)
    assert open_index(tmp_path / "index", chunk_tokens=30).add(pdf) == "added"
    assert open_index(tmp_path / "index", chunk_tokens=30).add(pdf) == "unchanged"
    assert open_index(tmp_path / "index", chunk_tokens=20).add(pdf) == "updated"


def test_vectors_are_kept_only_if_the_text_was_encoded_the_same_way(tmp_path, pdfs):
    pdf = write_pdf(pdfs / "A.pdf", [lines("cash and debt.")])
    encoded = []
    for config in (FilingConfig(30), FilingConfig(20), FilingConfig(20, with_title=False)):
        encoder = FakeEncoder()
        assert FilingIndex(tmp_path / "index", encoder, config).add(pdf) != "unchanged"
        encoded.append(encoder.encoded)
    assert encoded == [["A\ncash and debt."], [], ["cash and debt."]]


def test_a_failed_update_keeps_the_old_document(tmp_path, pdfs, monkeypatch):
    index = open_index(tmp_path / "index")
    index.add(write(pdfs, "A", seed=0))
    before = results(index)

    def crash(file, **arrays):
        file.write(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr("hybridsearch.rag.filing_index.np.savez", crash)
    with pytest.raises(OSError, match="disk full"):
        index.add(write(pdfs, "A", seed=1))
    assert results(index) == before
    assert results(open_index(tmp_path / "index")) == before
    assert not list((tmp_path / "index").glob("*.partial"))  # cleaned up on opening


def test_problems_are_reported(tmp_path, pdfs):
    index = open_index(tmp_path / "index")
    with pytest.raises(ValueError, match="no text"):
        index.add(write_pdf(pdfs / "scan.pdf", [[]]))
    with pytest.raises(ValueError, match="file name"):
        index.add(write_pdf(pdfs / "a b.pdf", [lines("cash")]))
    with pytest.raises(KeyError):
        index.remove("unknown")
    with pytest.raises(FileNotFoundError):
        index.sync(tmp_path / "missing")
    assert index.search_bm25("cash") == index.search_vectors("cash") == []


def test_sync_skips_damaged_files_and_carries_on(tmp_path, pdfs):
    (pdfs / "A.pdf").write_bytes(b"%PDF-1.4 cut off")
    write(pdfs, "B", seed=1)
    actions = {}
    index = open_index(tmp_path / "index")
    index.sync(pdfs, actions.__setitem__)
    assert actions["A"].startswith("skipped: ") and "cannot be opened" in actions["A"]
    assert [s.doc_id for s in index.segments] == ["B"]


def test_passages_name_their_document_and_page(tmp_path, pdfs):
    index = open_index(tmp_path / "index")
    index.add(write_pdf(pdfs / "3M_2018_10K.pdf", [lines("cash"), lines("goodwill")]))
    [passage] = index.search_bm25("goodwill")
    assert (passage.doc_id, passage.page, passage.text) == ("3M_2018_10K", 1, "goodwill")


def test_worked_example_in_docs(tmp_path, pdfs):
    index = FilingIndex(tmp_path / "index", FakeEncoder(), FilingConfig(30, k1=1.2, b=0.75))
    for name, text in [("acme", "cash cash debt"), ("bolt", "cash tax"), ("core", "debt")]:
        index.add(write_pdf(pdfs / f"{name}.pdf", [lines(text)]))
    before = {p.doc_id: p.score for p in index.search_bm25("cash")}
    index.remove("bolt")
    after = {p.doc_id: p.score for p in index.search_bm25("cash")}
    assert before == {
        "acme": pytest.approx(0.2686, abs=1e-4),
        "bolt": pytest.approx(0.2136, abs=1e-4),
    }
    assert after == {"acme": pytest.approx(0.3961, abs=1e-4)}
