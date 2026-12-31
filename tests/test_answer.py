import pytest
from make_pdf import lines, write_pdf
from test_filing_index import FakeEncoder

pytest.importorskip("pypdfium2")

from hybridsearch.rag.answer import Answerer, Source, build_prompt, is_on_page  # noqa: E402
from hybridsearch.rag.filing_index import FilingConfig, FilingIndex  # noqa: E402
from hybridsearch.rag.llm import Reply  # noqa: E402
from hybridsearch.rag.search import FilingSearch  # noqa: E402

CASH_FLOW = "Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373)"


class FakeModel:
    name = "fake"

    def __init__(self, answer="$1,577 million", answerable=True, citations=()):
        self.prompts: list[str] = []
        self.data = {
            "working": "",
            "answerable": answerable,
            "answer": answer,
            "citations": [{"source": n, "quote": quote} for n, quote in citations],
        }

    def reply(self, system, prompt, schema):
        self.prompts.append(prompt)
        assert set(schema["required"]) == set(self.data)
        return Reply(self.data, 100, 10, 0.001, 0.5)


@pytest.fixture
def search(tmp_path):
    index = FilingIndex(tmp_path / "index", FakeEncoder(), FilingConfig(12))
    pages = [
        lines("Capital spending rose. Cash was strong. Demand grew in most areas of the world."),
        lines("Capital spending of 1577 was the highest in years."),
    ]
    index.add(write_pdf(tmp_path / "3M_2018_10K.pdf", pages))
    return FilingSearch(index)


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        (CASH_FLOW, True),
        ("Purchases of property, plant and equipment (PP&E)  (1,577)", True),  # no separator
        ("purchases of PROPERTY plant and equipment", True),
        ("equipment (PP&E) | (1577)", True),
        ("equipment (PP&E) | (1,373)", False),  # skips a column, so the year would be wrong
        ("equipment (PP&E) | (1,57", False),  # part of a number
        ("(1.577)", False),
        ("Purchases of property and equipment", False),
        ("", False),
        ("...", False),
    ],
)
def test_quotes_must_be_on_the_page(quote, expected):
    assert is_on_page(quote, f"In millions | 2018 | 2017\n{CASH_FLOW}\nNet income") == expected


def test_decimals_and_thousands_are_different_numbers():
    assert is_on_page("1,577 million", "about 1577 million")
    assert not is_on_page("15.77 million", "about 1577 million")
    assert not is_on_page("5 million", "1.5 million")


def test_an_answer_with_a_verified_citation(search):
    model = FakeModel(citations=[(1, "Capital spending"), (1, "Capital spending"), (9, "Cash")])
    answer = Answerer(search, model).ask("capital spending")
    assert answer.text == "$1,577 million" and answer.reason is None
    [citation] = answer.citations  # the repeated one is listed once
    assert citation.doc_id == "3M_2018_10K" and citation.page == answer.sources[0].page
    assert answer.rejected == [{"source": 9, "quote": "Cash"}]  # there is no source 9
    assert answer.reply.cost_usd == 0.001


@pytest.mark.parametrize("citations", [(), [(1, "words that are not there")], [(0, "Capital")]])
def test_an_answer_without_a_verified_citation_is_not_shown(search, citations):
    answer = Answerer(search, FakeModel(citations=citations)).ask("capital spending")
    assert answer.text is None and answer.citations == []
    assert answer.reason == "no citation could be verified"
    assert len(answer.rejected) == len(citations)


@pytest.mark.parametrize("reply", [{"answerable": False}, {"answer": "  "}])
def test_the_model_can_abstain(search, reply):
    answer = Answerer(search, FakeModel(citations=[(1, "Capital")], **reply)).ask("capital")
    assert answer.text is None and answer.citations == []
    assert answer.reason == "the model found no answer in the sources"


def test_the_model_reads_whole_pages(search):
    model = FakeModel()
    sources = Answerer(search, model, pages=1).ask("Capital spending rose").sources
    assert len(sources) == 1
    segment = search.index.segments[0]
    chunks = [c.text for c in segment.chunks if c.page == sources[0].page]
    assert sources[0].text == "\n".join(chunks) and sources[0].text in model.prompts[0]


def test_nothing_found_costs_nothing(tmp_path):
    model = FakeModel()
    empty = FilingSearch(FilingIndex(tmp_path / "empty", FakeEncoder()))
    answer = Answerer(empty, model).ask("cash")
    assert (answer.text, answer.reason, model.prompts) == (None, "nothing found", [])


def test_prompt_numbers_sources_and_counts_pages_from_one():
    prompt = build_prompt("Why?", [Source("3M_2018_10K", 59, "a"), Source("3M_2018_10K", 0, "b")])
    assert prompt == (
        '<source number="1" filing="3M 2018 10K" page="60">\na\n</source>\n\n'
        '<source number="2" filing="3M 2018 10K" page="1">\nb\n</source>\n\n'
        "Question: Why?"
    )


def test_searches_replace_the_words_of_the_question(search):
    answerer = Answerer(search, FakeModel(), pages=1)
    first, second = ("Demand grew in most areas of the world.", "Capital spending of 1577")
    assert answerer.sources(first)[0].page == 0
    assert answerer.sources(first, [second])[0].page == 1


def test_the_question_still_says_which_filing_to_search(search):
    asked = []
    candidates = search.candidates
    search.candidates = lambda q, about=None: asked.append((q, about)) or candidates(q, about)
    Answerer(search, FakeModel()).sources("Gross margin of 3M in 2018?", ["net sales"])
    assert asked == [("net sales", "Gross margin of 3M in 2018?")]
