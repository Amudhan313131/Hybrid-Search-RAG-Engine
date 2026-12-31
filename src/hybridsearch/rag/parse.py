"""Turn a PDF page into paragraphs and tables.

A PDF stores no lines or tables, only characters with positions. This module puts them back
together:

  1. words that sit side by side form a line,
  2. a wide gap inside a line starts a new cell,
  3. consecutive lines form a block, and a block with rows of numbers is a table.

Characters are read in the order the file lists them, not from top to bottom. That order follows
the columns of a two-column page, where sorting by height would mix them.
"""

import ctypes
import re
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

# All relative to the height of the line.
_CELL_GAP = 0.9  # a wider gap than this starts a new cell
_BLOCK_GAP = 0.4  # more empty space than this between two lines starts a new paragraph

_NUMBER = re.compile(r"\(?-?[$€£]?\s*\(?\d[\d,]*(\.\d+)?\s*\)?\s*[%x]?\)?|[—–-]")
_LEADERS = re.compile(r"(?:[._]\s*){5,}")  # "Item 1 ........ 5" in a table of contents
_YEAR = re.compile(r"(19|20)\d\d")
_AMOUNTS = re.compile(r"[\d\s$€£,.%()—–-]+")  # a cell with nothing but numbers
_LINE_END_HYPHEN = "\x02"  # how PDFium reports it; the next line follows with no space
_BULLETS = frozenset("•·●▪■◦-–*")


@dataclass(frozen=True)
class Word:
    text: str
    left: float
    bottom: float
    right: float
    top: float


@dataclass
class Line:
    cells: list[str]
    bottom: float
    top: float

    @property
    def text(self) -> str:
        return " | ".join(self.cells)

    @property
    def is_row(self) -> bool:
        """A table row: at least one number after the first cell, and not a row of titles."""
        return not self.is_header and any(_NUMBER.fullmatch(cell) for cell in self.cells[1:])

    @property
    def is_header(self) -> bool:
        """Column titles: several cells, and any numbers in them are years."""
        numbers = [cell for cell in self.cells if _NUMBER.fullmatch(cell)]
        return len(self.cells) > 1 and all(_YEAR.fullmatch(number) for number in numbers)


@dataclass
class Block:
    """A paragraph, or a table with the lines that say what its columns mean."""

    lines: list[str]
    header: list[str] = field(default_factory=list)
    is_table: bool = False


def read_pages(path: Path) -> list[list[Block]]:
    """The blocks of every page. Page numbers count from 0."""
    document = pdfium.PdfDocument(path)
    try:
        return [to_blocks(to_lines(_words(page))) for page in document]
    finally:
        document.close()


def _words(page: pdfium.PdfPage) -> list[Word]:
    """Runs of characters between spaces. PDFium itself adds a space where it sees a gap."""
    text = page.get_textpage()
    count = text.count_chars()
    words: list[Word] = []
    letters: list[str] = []
    start = 0
    for i in range(count + 1):
        char = chr(raw.FPDFText_GetUnicode(text, i)) if i < count else " "
        split_word = char == _LINE_END_HYPHEN
        if split_word:
            char = "-"
        if not char.isspace() and char != "\0":
            if not letters:
                start = i
            letters.append(char)
        if letters and (char.isspace() or char == "\0" or split_word):
            left, bottom, right, top = _box(text, start)
            last = _box(text, start + len(letters) - 1)
            words.append(Word("".join(letters), left, bottom, max(right, last[2]), top))
            letters = []
    return words


def _box(text: pdfium.PdfTextPage, i: int) -> tuple[float, float, float, float]:
    """Left, bottom, right, top. The height is the font's, so a dash is as tall as a letter."""
    rect = raw.FS_RECTF()
    raw.FPDFText_GetLooseCharBox(text, i, ctypes.byref(rect))
    return rect.left, rect.bottom, rect.right, rect.top


def to_lines(words: list[Word]) -> list[Line]:
    rows: list[list[Word]] = []
    for word in words:
        if rows and _side_by_side(rows[-1], word):
            rows[-1].append(word)
        else:
            rows.append([word])
    return [line for line in map(_to_line, rows) if line.cells]


def _side_by_side(row: list[Word], word: Word) -> bool:
    """Whether the middle of either lies within the other's height, which still holds for a
    small raised footnote number."""
    bottom, top = row[-1].bottom, row[-1].top
    middle, row_middle = (word.bottom + word.top) / 2, (bottom + top) / 2
    return bottom <= middle <= top or word.bottom <= row_middle <= word.top


def _to_line(row: list[Word]) -> Line:
    row = sorted(row, key=lambda w: w.left)
    bottom, top = min(w.bottom for w in row), max(w.top for w in row)
    cells = [row[0].text]
    for before, word in zip(row, row[1:], strict=False):
        if word.left - before.right > _CELL_GAP * (top - bottom):
            cells.append(word.text)
        else:
            cells[-1] += " " + word.text
    cells = [cell for cell in (" ".join(_LEADERS.sub(" ", c).split()) for c in cells) if cell]
    return Line(_tidy(cells), bottom, top)


def _tidy(cells: list[str]) -> list[str]:
    """Give every amount its own cell, together with its currency and percent signs."""
    split: list[str] = []
    for cell in cells:
        if _AMOUNTS.fullmatch(cell):  # "37.1 % $ 580" is two amounts printed close together
            split += [part.strip() for part in re.split(r"(?<=[\d)%—])\s*(?=[$€£])", cell)]
        else:
            split.append(cell)
    joined: list[str] = []
    for cell in split:
        if joined and (joined[-1] in ("$", "€", "£") or cell in (")", "%", ")%")):
            joined[-1] += cell
        elif len(joined) == 1 and joined[0] in _BULLETS:
            joined[0] += " " + cell
        else:
            joined.append(re.sub(r"(?<=[$€£(])\s+|\s+(?=[%)])", "", cell))
    return joined


def to_blocks(lines: list[Line]) -> list[Block]:
    blocks: list[Block] = []
    start = 0
    while start < len(lines):
        stop = _table_end(lines, start)
        if stop > start:
            blocks.append(_table(lines[start:stop]))
        else:
            stop = start + 1
            while stop < len(lines) and _same_paragraph(lines, stop):
                stop += 1
            blocks.append(Block([line.text for line in lines[start:stop]]))
        start = stop
    return blocks


def _table_end(lines: list[Line], start: int) -> int:
    """Where the table starting at `start` ends, or `start` if there is none.

    A table has at least two rows of numbers. Up to three other lines in a row may sit between
    them: a sub-heading, or a label too long for one line.
    """
    if not (lines[start].is_row or lines[start].is_header):
        return start
    stop, rows, other = start, 0, 0
    for i in range(start, len(lines)):
        if lines[i].is_row or lines[i].is_header:
            rows += lines[i].is_row
            stop, other = i + 1, 0
        else:
            other += 1
            if other > 3:
                break
    return stop if rows >= 2 else start


def _table(lines: list[Line]) -> Block:
    first_row = next(i for i, line in enumerate(lines) if line.is_row)
    # The lines above it can end with a sub-heading, such as "Current assets:". That describes
    # only the next few rows, so it is not part of the header.
    split = first_row
    while split and len(lines[split - 1].cells) == 1 and lines[split - 1].text[0] != "(":
        split -= 1
    texts = [line.text for line in lines]
    return Block(texts[split:], header=texts[:split], is_table=True)


def _same_paragraph(lines: list[Line], i: int) -> bool:
    before, line = lines[i - 1], lines[i]
    gap = before.bottom - line.top
    if gap < -(before.top - before.bottom):  # higher up the page: the next column
        return False
    return gap <= _BLOCK_GAP * (line.top - line.bottom) and _table_end(lines, i) == i
