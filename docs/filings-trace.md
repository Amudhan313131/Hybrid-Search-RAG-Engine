# From a PDF table to an updated index, by hand

Checked by tests in `tests/test_parse.py`, `tests/test_chunk.py`, `tests/test_filing_index.py` and
`tests/test_filing_search.py`.

## 1. Positions become rows

A PDF does not store a table. It stores text with coordinates (x from the left, y from the bottom):

| x | y | Text |
|---|---|---|
| 50 | 700 | (In millions) |
| 300 | 700 | 2018 |
| 400 | 700 | 2017 |
| 50 | 688 | Cash flows from investing |
| 50 | 676 | Net income |
| 280 | 676 | $ |
| 300 | 676 | 5,363 |

- The first three share y = 700, so they are one line. The gaps between them are wider than normal
  spaces, so they are three cells: `(In millions) | 2018 | 2017`.
- Its numbers are all years, so this line holds column titles.
- `Cash flows from investing` is one cell with rows below it: a sub-heading.
- `$` is joined with the number after it: `Net income | $5,363`.

## 2. Rows become chunks

Take a limit of 7 words. `|` counts as a word:

```
a | 1        3 words
b | 2        3 words, 6 so far
Investing:   1 word, 7 so far
c | 3        does not fit
```

Cutting here would leave `Investing:` at the end of a chunk without its rows. It moves to the next
chunk, giving `a | 1, b | 2` and `Investing:, c | 3`. If the table has a name and column titles,
both chunks also start with those.

## 3. Deleting a filing changes the scores of the others

Three filings with one chunk each. The document's name is searched too:

| Filing | Words | Length | "cash" appears |
|---|---|---|---|
| acme | acme cash cash debt | 4 | 2 |
| bolt | bolt cash tax | 3 | 1 |
| core | core debt | 2 | 0 |

Search for "cash" with k1 = 1.2 and b = 0.75. BM25 needs three numbers about the whole collection,
which are counted again after every change:

| | All three | After deleting bolt |
|---|---|---|
| Chunks | 3 | 2 |
| Chunks with "cash" | 2 | 1 |
| Average length | 9 / 3 = 3 | 6 / 2 = 3 |
| idf | ln(1 + 1.5 / 2.5) = 0.4700 | ln(1 + 1.5 / 1.5) = 0.6931 |

For acme, K = 1.2 × (0.25 + 0.75 × 4 / 3) = 1.5, so its term part is 2 / (2 + 1.5) = 0.5714.

- Before: 0.4700 × 0.5714 = **0.2686**
- After: 0.6931 × 0.5714 = **0.3961**

Nothing in acme's file changed, but its score did, because "cash" became rarer. If the totals were
stored and corrected instead of counted again, any slip would make the index drift away from a full
rebuild.

## 4. Working out where to search

Question: "What is 3M's FY2018 capital expenditure?"

| Step | Result |
|---|---|
| Spell out the period | "What is 3M's fiscal year 2018 capital expenditure?" |
| Companies named | 3M |
| Years named | 2018 |
| Filings searched | only `3M_2018_10K`, out of 358 |

"Revenue growth from FY21 to FY22" picks the filing for 2022, because it also reports 2021.
