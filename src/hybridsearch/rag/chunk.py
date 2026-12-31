"""Cut pages into chunks: the pieces of text that are searched, and later cited.

- A chunk never crosses a page, so citing a chunk also cites the page.
- Paragraphs and tables stay whole when they fit, and small neighbours share a chunk.
- A table that is too long is cut between rows, and every part repeats the column titles.
  Without them "1,577" could be any year, in dollars or in millions.
- Nothing is dropped, so every word on a page is in at least one of its chunks.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from hybridsearch.rag.parse import Block

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_BULLET = re.compile(r"[•·●▪■◦*–]\s")
# Lines above a table that may belong to it: its name, the units, or stacked column titles.
_CAPTION_LINES = 12
_CAPTION_CHARS = 80


@dataclass(frozen=True)
class Chunk:
    page: int  # counts from 0
    text: str


def chunk_page(
    blocks: Sequence[Block], page: int, count_tokens: Callable[[str], int], max_tokens: int
) -> list[Chunk]:
    """`count_tokens` must give the same total for a text as for its words counted apart."""
    chunks: list[Chunk] = []
    lines: list[str] = []
    used = 0
    for piece in _pieces(blocks, count_tokens, max_tokens):
        size = sum(map(count_tokens, piece))
        if lines and used + size > max_tokens:
            chunks.append(Chunk(page, "\n".join(lines)))
            lines, used = [], 0
        lines += piece
        used += size
    if lines:
        chunks.append(Chunk(page, "\n".join(lines)))
    return chunks


def _pieces(
    blocks: Sequence[Block], count_tokens: Callable[[str], int], max_tokens: int
) -> Iterator[list[str]]:
    """Groups of lines that should stay together, none longer than `max_tokens`."""
    for block in _with_captions(blocks):
        if not block.is_table:
            header, parts = [], _paragraph(block.lines)
            if sum(map(count_tokens, parts)) > max_tokens:
                parts = [s for part in parts for s in _SENTENCE_END.split(part)]
        else:
            header, parts = block.header, block.lines
            if sum(map(count_tokens, header)) > max_tokens // 2:  # too long to repeat
                header, parts = [], header + parts
        room = max_tokens - sum(map(count_tokens, header))
        piece: list[str] = []
        used = 0
        for part in (s for whole in parts for s in _split_words(whole, count_tokens, room)):
            size = count_tokens(part)
            if piece and used + size > room:
                # A sub-heading belongs with the rows below it.
                moved = [piece.pop()] if block.is_table and _is_sub_heading(piece) else []
                yield header + piece
                piece, used = moved, sum(map(count_tokens, moved))
            if piece and used + size > room:  # the sub-heading and this row do not fit together
                yield header + piece
                piece, used = [], 0
            piece.append(part)
            used += size
        yield header + piece


def _is_sub_heading(rows: list[str]) -> bool:
    return len(rows) > 1 and " | " not in rows[-1]


def _with_captions(blocks: Sequence[Block]) -> list[Block]:
    """Move the short lines just above a table into its header, so they are repeated too."""
    result: list[Block] = []
    for block in blocks:
        if block.is_table:
            caption: list[str] = []
            while (
                result
                and not result[-1].is_table
                and len(caption) + len(result[-1].lines) <= _CAPTION_LINES
                and all(len(line) <= _CAPTION_CHARS for line in result[-1].lines)
            ):
                caption = result.pop().lines + caption
            block = Block(block.lines, caption + block.header, is_table=True)
        result.append(block)
    return result


def _paragraph(lines: Sequence[str]) -> list[str]:
    """Undo line wrapping. Bullet points keep their own lines."""
    joined: list[str] = []
    for line in lines:
        if not joined or _BULLET.match(line):
            joined.append(line)
        else:
            joined[-1] += ("" if joined[-1].endswith("-") else " ") + line
    return joined


def _split_words(text: str, count_tokens: Callable[[str], int], limit: int) -> Iterator[str]:
    """Last resort for a sentence or row that is too long by itself."""
    if count_tokens(text) <= limit:
        yield text
        return
    words = text.split()
    if len(words) == 1:
        halves = text[: len(text) // 2], text[len(text) // 2 :]
    else:
        halves = " ".join(words[: len(words) // 2]), " ".join(words[len(words) // 2 :])
    for half in halves:
        yield from _split_words(half, count_tokens, limit)
