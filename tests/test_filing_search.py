import pytest
from make_pdf import lines, write_pdf
from test_filing_index import FakeEncoder

pytest.importorskip("pypdfium2")

from hybridsearch.rag.filing_index import FilingConfig, FilingIndex  # noqa: E402
from hybridsearch.rag.search import Filing, FilingSearch, Scope  # noqa: E402

FILINGS = {
    "3M_2018_10K": Filing("3M", 2018),
    "3M_2019_10K": Filing("3M", 2019),
    "MGM_2019_10K": Filing("MGM Resorts", 2019),
    "AWK_2019_10K": Filing("American Water Works", 2019),
}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is 3M's FY2018 capex?", {"3M_2018_10K"}),
        ("3M capex growth from FY18 to FY19", {"3M_2019_10K"}),  # the later one has both
        ("3M capex in 2023", {"3M_2018_10K", "3M_2019_10K"}),  # no such filing
        ("What drove MGM margins?", {"MGM_2019_10K"}),
        ("AmericanWaterWorks dividends", {"AWK_2019_10K"}),
        ("Which American company paid dividends?", None),  # one word of a name is not enough
        ("A 13M loan", None),
        ("Who paid dividends in 2018?", {"3M_2018_10K"}),
    ],
)
def test_scope(question, expected):
    assert Scope(FILINGS).documents(question) == expected


def test_scope_can_ignore_the_year():
    documents = Scope(FILINGS, use_year=False).documents("3M in 2018")
    assert documents == {"3M_2018_10K", "3M_2019_10K"}


@pytest.fixture
def index(tmp_path):
    index = FilingIndex(tmp_path / "index", FakeEncoder(), FilingConfig(30))
    for doc_id in FILINGS:
        index.add(write_pdf(tmp_path / f"{doc_id}.pdf", [lines("capital expenditure")] * 2))
    return index


def test_only_filings_in_scope_are_returned(index):
    found = FilingSearch(index, Scope(FILINGS)).search("3M capital expenditure FY2019", 100)
    assert {(p.doc_id, p.page) for p in found} == {("3M_2019_10K", 0), ("3M_2019_10K", 1)}


def test_without_a_scope_everything_is_searched(index):
    assert len(FilingSearch(index).search("3M capital expenditure FY2019", 100)) == 8


def test_an_empty_index_finds_nothing(tmp_path):
    assert FilingSearch(FilingIndex(tmp_path, FakeEncoder())).search("cash") == []


def test_a_scope_without_indexed_filings_finds_nothing(index):
    index.remove("MGM_2019_10K")
    assert FilingSearch(index, Scope(FILINGS)).search("MGM cash") == []


def test_rewritten_words_can_keep_the_scope_of_the_question(index):
    search = FilingSearch(index, Scope(FILINGS))
    by_words, by_vector = search.candidates("cash", about="3M capital expenditure FY2019")
    rows = {hit.doc_id for hit in [*by_words, *by_vector]}
    assert {index.joined.chunks[row][0] for row in rows} == {"3M_2019_10K"}
