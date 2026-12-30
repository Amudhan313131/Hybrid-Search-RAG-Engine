# BM25 by hand

This is the example checked by `test_worked_example` in `tests/test_bm25.py`.

| doc | text | length |
|---|---|---|
| 0 | red running shoes | 3 |
| 1 | red red dress | 3 |
| 2 | blue running shoes shoes | 4 |

N = 3, average length = 10/3, k1 = 1.2, b = 0.75. Query: `red shoes`.

**Index.** `red -> [(0,1), (1,2)]`, `shoes -> [(0,1), (2,2)]`, as (doc, tf) pairs.

**Rarity.** Both terms appear in 2 of 3 documents:
idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6) = 0.4700

**Length discount.** K = 1.2 * (0.25 + 0.75 * length / 3.333)
- length 3: K = 1.11
- length 4: K = 1.38

**Score.** Each matching term adds idf * tf / (tf + K):

| doc | red | shoes | total |
|---|---|---|---|
| 0 | 0.4700 * 1/2.11 = 0.2228 | 0.4700 * 1/2.11 = 0.2228 | **0.4455** |
| 1 | 0.4700 * 2/3.11 = 0.3023 | 0 | **0.3023** |
| 2 | 0 | 0.4700 * 2/3.38 = 0.2781 | **0.2781** |

Document 0 wins because it matches both terms. Saying "red" twice does not double the
score (0.3023, not 0.4455). Document 1 beats document 2 only because it is shorter.
