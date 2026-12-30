# Hybrid Search & RAG Engine

Product search with BM25, HNSW and a learned re-ranker, followed by cited question answering over
financial filings. The indexes are written from scratch.

**Status: milestone 2 of 10.** BM25 is built, tuned and measured. Vector search is next.

## Run it

Needs [uv](https://docs.astral.sh/uv/), about 2 GB of disk and 2 GB of free memory.

```bash
uv sync
uv run hybridsearch download
uv run hybridsearch build
uv run hybridsearch search "usb c cable 6ft"
```

Tests: `uv run pytest`

## Results so far

ESCI test split, 8,956 English queries. Brackets are 95% bootstrap confidence intervals. "Untuned"
is BM25 with all text fields, no stemming, k1 = 1.2 and b = 0.75. Settings were tuned on train
queries only.

**Searching all 1,215,854 products**

| | BM25 untuned | BM25 tuned |
|---|---|---|
| nDCG@10 | 0.253 [0.247, 0.259] | **0.288 [0.282, 0.294]** |
| Recall@100 of Exact products | 0.477 [0.470, 0.485] | 0.501 [0.493, 0.508] |
| Share of top 10 that has a label | 0.261 [0.256, 0.267] | 0.292 [0.286, 0.298] |

About 70% of the top 10 has no label and counts as wrong, so these scores understate real quality.
Use them to compare systems, not as absolute quality.

**Re-ranking only the labelled products (ESCI Task 1)**

| | Random | BM25 tuned |
|---|---|---|
| nDCG, full list | 0.747 [0.744, 0.749] | 0.829 [0.826, 0.832] |
| nDCG, full list, published gains | 0.714 [0.711, 0.717] | 0.809 [0.806, 0.813] |

The dataset's authors report 0.83 for their fine-tuned models, across three languages. Their
script swaps the gains of two labels, which the last row copies
([decision 10](docs/DECISIONS.md)).

Reproduce with `uv run python benchmarks/tune_bm25.py` (builds eight indexes, needs 12 GB of
memory, or 6 GB with `--builders 1`), then `uv run python benchmarks/bm25_baseline.py`.

## Index size and speed

| Postings | Build time | Peak memory | Size on disk | Query p50 | Query p99 |
|---|---|---|---|---|---|
| 19,669,341 | 34.6 s | 1.1 GB | 147 MB | 3.6 ms | 13.1 ms |

Single process, Intel Xeon at 2.10 GHz. Query times cover 500 dev queries, scoring and top 10 only,
with no server.

## Docs

- [Plan](docs/PLAN.md)
- [Decision log](docs/DECISIONS.md)
- [Bug diary](docs/BUG_DIARY.md)
- [BM25 by hand](docs/bm25-trace.md)
- [nDCG by hand](docs/ndcg-trace.md)

Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache-2.0).
