import pytest
from make_pdf import lines, write_pdf

pytest.importorskip("pypdfium2")

from hybridsearch.rag.parse import read_pages  # noqa: E402


def parse(tmp_path, *pages):
    return read_pages(write_pdf(tmp_path / "a.pdf", list(pages)))


def test_a_table_keeps_each_number_in_its_row_and_column(tmp_path):
    [blocks] = parse(
        tmp_path,
        [
            (50, 700, "(In millions)"), (300, 700, "2018"), (400, 700, "2017"),
            (50, 688, "Cash flows from investing"),
            # The dollar sign and the number are far apart, and so is the closing bracket.
            (50, 676, "Net income"), (280, 676, "$"), (300, 676, "5,363"),
            (380, 676, "$"), (400, 676, "4,869"),
            (50, 664, "Purchases of equipment"), (300, 664, "(1,577"), (335, 664, ")"),
            (400, 664, "(1,373"), (435, 664, ")"),
        ],
    )  # fmt: skip
    [table] = blocks
    assert table.is_table
    assert table.header == ["(In millions) | 2018 | 2017"]  # not the sub-heading below it
    assert table.lines == [
        "Cash flows from investing",
        "Net income | $5,363 | $4,869",
        "Purchases of equipment | (1,577) | (1,373)",
    ]


def test_two_amounts_printed_close_together_become_two_cells(tmp_path):
    rows = [(50, y, "Sales") for y in (700, 688)] + [(300, y, "37.1 % $ 580") for y in (700, 688)]
    [[table]] = parse(tmp_path, sorted(rows, key=lambda r: (-r[1], r[0])))
    assert table.lines == ["Sales | 37.1% | $580"] * 2


def test_empty_space_separates_paragraphs(tmp_path):
    [blocks] = parse(tmp_path, lines("One", "goes on", top=700) + lines("Two", top=640))
    assert [b.lines for b in blocks] == [["One", "goes on"], ["Two"]]
    assert not any(b.is_table for b in blocks)


def test_columns_are_read_one_after_the_other(tmp_path):
    left, right = lines("left one", "left two"), lines("right one", "right two")
    [blocks] = parse(tmp_path, left + [(350, y, t) for _, y, t in right])
    assert [b.lines for b in blocks] == [["left one", "left two"], ["right one", "right two"]]


def test_year_only_lines_are_titles_not_rows(tmp_path):
    years = [(x, y, "2018") for y in (700, 688) for x in (50, 300)]
    [blocks] = parse(tmp_path, years)
    assert not any(b.is_table for b in blocks)


def test_dot_leaders_are_dropped(tmp_path):
    [[block]] = parse(tmp_path, lines("Risk Factors ........................ 12"))
    assert block.lines == ["Risk Factors 12"]


def test_page_numbers_match_the_pdf_even_after_a_blank_page(tmp_path):
    pages = parse(tmp_path, lines("first"), [], lines("third"))
    assert [[b.lines for b in page] for page in pages] == [[["first"]], [], [["third"]]]
