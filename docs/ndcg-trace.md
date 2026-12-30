# nDCG by hand

This is the example checked by `test_ndcg_worked_example` in `tests/test_metrics.py`.

A query has three labelled products: one Exact (gain 1), one Substitute (gain 0.1) and one
Irrelevant (gain 0). A system ranks them Substitute, Exact, Irrelevant.

Each rank divides the gain by log2(rank + 1), so being lower down is worth less:

| rank | discount | our order | contributes | best order | contributes |
|---|---|---|---|---|---|
| 1 | 1 / log2(2) = 1 | S, 0.1 | 0.1 | E, 1 | 1 |
| 2 | 1 / log2(3) = 0.6309 | E, 1 | 0.6309 | S, 0.1 | 0.0631 |
| 3 | 1 / log2(4) = 0.5 | I, 0 | 0 | I, 0 | 0 |
| **DCG** | | | **0.7309** | | **1.0631** |

nDCG = 0.7309 / 1.0631 = **0.6876**

One swap at the top costs about 0.31. The same swap at ranks 9 and 10 would hardly matter.
