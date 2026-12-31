"""Words of filings and of questions about them, for BM25."""

import re

from hybridsearch.tokenize import tokenize

_FISCAL_YEAR = re.compile(r"\b[FC]Y\s*['’]?(\d{4}|\d{2})\b", re.IGNORECASE)
_QUARTER = re.compile(r"\b(?:Q([1-4])|([1-4])Q)(?:\s*(?:of\s+)?['’]?(20\d{2}|\d{2})\b|\b)", re.I)
_YEAR_THEN_QUARTER = re.compile(r"\b(20\d{2})\s*Q([1-4])\b", re.IGNORECASE)


def spell_out_periods(text: str) -> str:
    """ "FY22" becomes "fiscal year 2022" and "Q2'2023" becomes "Q2 2023".

    Analysts write "FY2018" as one word, while a filing says "2018". Without this the year, often
    the most important word of a question, matches nothing.
    """
    text = _YEAR_THEN_QUARTER.sub(r"Q\2 \1", text)
    text = _FISCAL_YEAR.sub(lambda m: f"fiscal year {_full_year(m[1])}", text)
    return _QUARTER.sub(
        lambda m: f"Q{m[1] or m[2]}" + (f" {_full_year(m[3])}" if m[3] else ""), text
    )


def filing_terms(text: str) -> list[str]:
    return tokenize(spell_out_periods(text), stem=True)


def _full_year(digits: str) -> str:
    return digits if len(digits) == 4 else f"20{digits}"
