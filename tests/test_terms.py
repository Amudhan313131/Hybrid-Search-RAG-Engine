import pytest

from hybridsearch.rag.terms import filing_terms, spell_out_periods


@pytest.mark.parametrize(
    ("written", "spelled_out"),
    [
        ("FY2018 capex", "fiscal year 2018 capex"),
        ("from FY21 to FY 2022", "from fiscal year 2021 to fiscal year 2022"),
        ("FY'23", "fiscal year 2023"),
        ("As of Q2'2023", "As of Q2 2023"),
        ("Q2 of FY2023", "Q2 of fiscal year 2023"),
        ("2Q23 and 3Q", "Q2 2023 and Q3"),
        ("Best Buy 2024Q2 10-Q", "Best Buy Q2 2024 10-Q"),
        ("Q2 results, 25 stores", "Q2 results, 25 stores"),
        ("COVID-19 in 2020", "COVID-19 in 2020"),
    ],
)
def test_periods_are_spelled_out(written, spelled_out):
    assert spell_out_periods(written) == spelled_out


def test_a_question_and_a_filing_share_the_year():
    assert "2018" in filing_terms("What is the FY2018 capital expenditure for 3M?")
