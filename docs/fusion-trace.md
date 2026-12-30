# Fusion by hand

Checked by tests in `tests/test_fusion.py`. Two systems rank products for one query:

| Rank | BM25 | Vectors |
|---|---|---|
| 1 | product 1 (12.0) | product 2 (0.80) |
| 2 | product 2 (9.0) | product 4 (0.78) |
| 3 | product 3 (2.0) | product 1 (0.70) |

## By rank (reciprocal rank fusion, c = 60)

Each list gives 1 / (60 + rank):

| Product | From BM25 | From vectors | Total |
|---|---|---|---|
| 2 | 1/62 = 0.01613 | 1/61 = 0.01639 | **0.03252** |
| 1 | 1/61 = 0.01639 | 1/63 = 0.01587 | **0.03227** |
| 4 | | 1/62 = 0.01613 | **0.01613** |
| 3 | 1/63 = 0.01587 | | **0.01587** |

Products in both lists score about double, so agreement between the systems matters most.

## By score

Rescale each list to run from 0 to 1, then average:

| Product | BM25, (score - 2) / 10 | Vectors, (score - 0.70) / 0.10 | Average |
|---|---|---|---|
| 2 | 0.7 | 1.0 | **0.85** |
| 1 | 1.0 | 0.0 | **0.50** |
| 4 | | 0.8 | **0.40** |
| 3 | 0.0 | | **0.00** |

The order is the same here, but the gaps are not. Product 2 now wins clearly, and product 1 loses
its vector credit because it was that list's weakest result.

## Re-ranking, blended with the fused score

The re-ranker scores three fused results. Both columns are rescaled to run from 0 to 1, then
averaged:

| Product | Fused score | Re-ranker, raw | Re-ranker, rescaled | Average |
|---|---|---|---|---|
| 1 | 1.0 | -5 | 0.0 | **0.50** |
| 2 | 0.9 | 4 | 0.9 | **0.90** |
| 3 | 0.0 | 5 | 1.0 | **0.50** |

The re-ranker alone would order them 3, 2, 1. Blended, product 2 wins because both like it.
Products 1 and 3 tie, and ties go to the lower id. The real system gives the re-ranker 0.6 rather
than half.
