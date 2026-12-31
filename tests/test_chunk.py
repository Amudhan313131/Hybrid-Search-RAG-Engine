import random

import pytest

pytest.importorskip("pypdfium2")

from hybridsearch.rag.chunk import chunk_page  # noqa: E402
from hybridsearch.rag.parse import Block  # noqa: E402


def count(text: str) -> int:
    return len(text.split())


def table(n_rows, header=("(In millions) | 2018",)):
    return Block([f"row{i} | {i}" for i in range(n_rows)], list(header), is_table=True)


def test_small_neighbours_share_a_chunk():
    chunks = chunk_page([Block(["one two"]), Block(["three four"])], 7, count, 10)
    assert [(c.page, c.text) for c in chunks] == [(7, "one two\nthree four")]


def test_every_part_of_a_long_table_repeats_its_name_and_column_titles():
    blocks = [Block(["Balance Sheet"]), table(8)]  # 6 words of header, 3 per row
    chunks = chunk_page(blocks, 0, count, 15)
    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.text.startswith("Balance Sheet\n(In millions) | 2018\nrow")


def test_a_long_paragraph_above_a_table_is_not_repeated():
    blocks = [Block(["word " * 20 + "end."]), table(8)]
    chunks = chunk_page(blocks, 0, count, 25)
    assert sum("end." in c.text for c in chunks) == 1


def test_a_sub_heading_moves_along_with_the_rows_below_it():
    rows = ["a | 1", "b | 2", "Investing:", "c | 3", "d | 4"]
    chunks = chunk_page([Block(rows, is_table=True)], 0, count, 7)
    assert [c.text for c in chunks] == ["a | 1\nb | 2", "Investing:\nc | 3\nd | 4"]


def test_long_paragraphs_are_cut_between_sentences():
    chunks = chunk_page([Block(["First one is", "here. Second one here."])], 0, count, 5)
    assert [c.text for c in chunks] == ["First one is here.", "Second one here."]


def test_a_word_split_over_two_lines_is_joined():
    [chunk] = chunk_page([Block(["a non-", "cash charge"])], 0, count, 10)
    assert chunk.text == "a non-cash charge"


def test_an_empty_page_has_no_chunks():
    assert chunk_page([], 0, count, 10) == []


@pytest.mark.parametrize("seed", range(20))
def test_nothing_is_lost_and_no_chunk_is_too_long(seed):
    rng = random.Random(seed)

    def text(most):
        return " ".join(f"w{rng.randrange(10**6)}" for _ in range(rng.randint(1, most)))

    blocks = []
    for _ in range(12):
        body = [text(30) + rng.choice(["", ".", " | 5"]) for _ in range(rng.randint(1, 6))]
        is_table = rng.random() < 0.5
        header = [text(12) for _ in range(rng.randint(0, 3))] if is_table else []
        blocks.append(Block(body, header, is_table))

    chunks = chunk_page(blocks, 0, count, 20)
    assert max(count(c.text) for c in chunks) <= 20
    words = " ".join(" ".join(b.header + b.lines) for b in blocks).split()
    assert set(words) <= set(" ".join(c.text for c in chunks).split())
