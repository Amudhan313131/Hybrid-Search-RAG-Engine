"""Search over filings: BM25 and vectors, fused, within the filings a question is about.

Filings of one company repeat almost the same sentences every year, and 40 companies' balance
sheets look alike. So the words of a passage say little about *which* filing it is from. If a
question names a company or a year, only those filings are searched.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hybridsearch.bm25 import Hit
from hybridsearch.fusion import fuse_scores
from hybridsearch.rag.filing_index import FilingIndex, Passage
from hybridsearch.rag.terms import filing_terms, spell_out_periods

_DEPTH = 200  # chunks taken from each search
_VECTOR_WEIGHT = 0.6  # chosen by benchmarks/tune_filing_scope.py
_YEAR = re.compile(r"\b20[0-2]\d\b")


@dataclass(frozen=True)
class Filing:
    company: str
    year: int  # the year it reports on, not the year it was published


class Scope:
    """Works out which filings a question is about."""

    def __init__(self, filings: Mapping[str, Filing], use_year: bool = True):
        self._filings = filings
        self._use_year = use_year
        self._names = {f.company: _name_pattern(f.company) for f in filings.values()}

    def documents(self, question: str) -> set[str] | None:
        """The filings to search, or None for all of them.

        With several years, the latest counts: a filing also reports the years before it. If
        the company has no filing of that year, all of the company's filings are searched.
        """
        named = {name for name, pattern in self._names.items() if pattern.search(question)}
        found = {d: f for d, f in self._filings.items() if not named or f.company in named}
        years = [int(year) for year in _YEAR.findall(spell_out_periods(question))]
        if self._use_year and years:
            found = {d: f for d, f in found.items() if f.year == max(years)} or found
        return set(found) if len(found) < len(self._filings) else None


class FilingSearch:
    def __init__(
        self,
        index: FilingIndex,
        scope: Scope | None = None,
        vector_weight: float = _VECTOR_WEIGHT,
    ):
        self.index = index
        self._scope = scope
        self._weights = (1 - vector_weight, vector_weight)

    def search(self, question: str, k: int = 10) -> list[Passage]:
        if not self.index.segments:
            return []
        joined = self.index.joined  # an update swaps it, so this search is unaffected
        return joined.passages(self.fuse(*self.candidates(question))[:k])

    def candidates(self, question: str, about: str | None = None) -> tuple[list[Hit], list[Hit]]:
        """The best chunks by words and by meaning, as rows of the joined index.

        `about` is the text that says which company and year, if it is not the question itself.
        """
        joined = self.index.joined
        documents = self._scope.documents(about or question) if self._scope else None
        allowed = joined.rows_of(documents)
        return (
            joined.bm25.search(filing_terms(question), _DEPTH, allowed),
            joined.nearest(self.index.encode_query(question), _DEPTH, allowed),
        )

    def fuse(self, by_words: Sequence[Hit], by_vector: Sequence[Hit]) -> list[Hit]:
        return fuse_scores([by_words, by_vector], self._weights)


def _name_pattern(company: str) -> re.Pattern[str]:
    """Matches the name, or its first word if that is an abbreviation, like "MGM" or "3M"."""
    names = [company]
    first = company.split()[0]
    if len(first) > 1 and (first.isupper() or first[0].isdigit()):
        names.append(first)
    either = "|".join(re.escape(name).replace(r"\ ", r"\s*") for name in names)
    return re.compile(rf"(?<!\w)(?:{either})(?!\w)", re.IGNORECASE)
