"""Lets a language model write the searches for a question.

"Gross margin" is never printed on an income statement, which says "net sales" and "cost of
sales". A model knows that, and can write the words that are on the page.
"""

from collections.abc import Sequence

from hybridsearch.bm25 import Hit
from hybridsearch.fusion import fuse_ranks
from hybridsearch.rag.llm import LanguageModel, Reply
from hybridsearch.rag.search import FilingSearch

SYSTEM = """\
You help a search engine find the pages of company filings (10-K, 10-Q, 8-K, earnings releases) \
that hold what is needed to answer a question. The engine compares words and meaning with short \
passages, and already knows which company and year to search.

Write one to three searches, each for a different page that is needed. Use the words that are \
printed there: the title of the statement, note or section, and the names of the line items. For \
a ratio, name the line items it is calculated from, not the ratio. Leave out the company, the \
year and any instructions about the format of the answer.\
"""
SCHEMA = {
    "type": "object",
    "properties": {"searches": {"type": "array", "items": {"type": "string"}}},
    "required": ["searches"],
    "additionalProperties": False,
}


def write_searches(model: LanguageModel, question: str) -> Reply:
    return model.reply(SYSTEM, question, SCHEMA)


def search_with(search: FilingSearch, question: str, searches: Sequence[str]) -> list[Hit]:
    """Runs each search and merges the results by rank. The company and the year still come from
    the question, because the searches leave them out. Without searches, the question is used."""
    if not searches:
        return search.fuse(*search.candidates(question))
    found = [search.fuse(*search.candidates(words, about=question)) for words in searches]
    return fuse_ranks(found, [1.0] * len(found))
