# Hybrid Search & RAG Engine

Product search with BM25, HNSW and a learned re-ranker, followed by cited question answering over
financial filings. The indexes are written from scratch.

**Status: milestone 4 of 10.** The full search pipeline is built and measured: BM25 and vector search
are fused, then a re-ranker trained on shopping queries reorders the top 50. The API is next. Until
then the `search` command runs BM25 or vector search, not the full pipeline.

**Headline:** nDCG@10 of 0.349 against 0.288 for tuned BM25, searching 1.2 million products for 8,956
unseen test queries.

## Run it

Needs [uv](https://docs.astral.sh/uv/), about 2 GB of disk and 2 GB of free memory.

```bash
uv sync
uv run hybridsearch download
uv run hybridsearch build
uv run hybridsearch search "usb c cable 6ft"
```

Vector search needs another 8 GB of disk on Linux (mostly PyTorch), plus the time to encode 1.2 million products. That took
about 40 minutes on a 4-core server CPU. Use `--bf16` only if your CPU has AMX or AVX512-BF16.

```bash
uv sync --extra encoder
uv run hybridsearch embed --bf16
uv run hybridsearch build-hnsw
uv run hybridsearch search --vector "usb c cable 6ft"
```

Tests: `uv run pytest`

## What each component adds

ESCI test split, 8,956 English queries, searching all 1,215,854 products. Brackets are 95% bootstrap
confidence intervals. All settings and the re-ranker's training used train queries only.

| System | nDCG@10 | Recall@100 | nDCG@10, labelled results only |
|---|---|---|---|
| BM25 | 0.288 [0.282, 0.294] | 0.501 [0.493, 0.508] | 0.618 [0.612, 0.623] |
| Vectors (HNSW) | 0.260 [0.255, 0.266] | 0.499 [0.492, 0.507] | 0.644 [0.638, 0.649] |
| BM25 + vectors | 0.322 [0.316, 0.328] | 0.577 [0.570, 0.584] | 0.676 [0.670, 0.680] |
| BM25 + re-ranker | 0.321 [0.315, 0.327] | 0.501 [0.493, 0.508] | 0.634 [0.628, 0.639] |
| Vectors + re-ranker | 0.305 [0.299, 0.311] | 0.499 [0.492, 0.507] | 0.658 [0.652, 0.664] |
| **BM25 + vectors + re-ranker** | **0.349 [0.343, 0.355]** | 0.577 [0.570, 0.584] | **0.690 [0.685, 0.695]** |
| The same, re-ranker not trained on ESCI | 0.332 [0.326, 0.338] | 0.577 [0.570, 0.584] | 0.676 [0.670, 0.681] |

Only a third of the final top 10 has a label. The rest count as wrong in the first two columns, so
use those to compare systems, not as absolute quality. Re-ranking the top 50 cannot change
recall@100.

Time per query, one at a time with no server, on 4 cores of an Intel Xeon at 2.10 GHz, 500 dev
queries:

| Precision | Encode query | BM25 | HNSW | Fuse | Re-rank 50 | Total p50 | Total p99 |
|---|---|---|---|---|---|---|---|
| bf16 (needs AMX or AVX512-BF16) | 13.6 ms | 11.4 ms | 4.7 ms | 1.6 ms | 75.1 ms | 109.9 ms | 211.3 ms |
| fp32 | 15.0 ms | 12.8 ms | 5.8 ms | 1.7 ms | 230.2 ms | 273.3 ms | 520.9 ms |

Each step shows its median. Timings moved by 20% or more between runs.

To reproduce, run the steps in "Run it", then these. Leave out `--bf16` if your CPU lacks it.
Training took 58 minutes and
the ablation about 30.

```bash
uv run python benchmarks/tune_bm25.py
uv run python benchmarks/train_reranker.py --bf16
uv run python benchmarks/tune_hybrid.py --bf16
uv run python benchmarks/hybrid_ablation.py --bf16
uv run python benchmarks/hybrid_latency.py --bf16
```

## Each search system on its own

"Untuned" is BM25 with all text fields, no stemming, k1 = 1.2 and b = 0.75.

**Searching all 1,215,854 products**

| | BM25 untuned | BM25 tuned | Vector search (HNSW) |
|---|---|---|---|
| nDCG@10 | 0.253 [0.247, 0.259] | **0.288 [0.282, 0.294]** | 0.260 [0.255, 0.266] |
| Recall@100 of Exact products | 0.477 [0.470, 0.485] | 0.501 [0.493, 0.508] | 0.499 [0.492, 0.507] |
| Recall@1000 of Exact products | 0.695 [0.688, 0.702] | 0.709 [0.702, 0.715] | **0.735 [0.728, 0.742]** |
| Share of top 10 that has a label | 0.261 [0.256, 0.267] | 0.292 [0.286, 0.298] | 0.261 [0.255, 0.267] |

The HNSW column uses ef = 1000, because recall@1000 needs 1,000 results. Vector search is worse
than BM25 on its own, but it finds different products. Each one's top 100 has
about 10% of the Exact products that the other's misses.

Over 70% of the top 10 has no label and counts as wrong, so these scores understate real quality.
Use them to compare systems, not as absolute quality.

**Re-ranking only the labelled products (ESCI Task 1)**

| | Random | BM25 tuned | Vectors | Trained re-ranker |
|---|---|---|---|---|
| nDCG, full list | 0.747 [0.744, 0.749] | 0.829 [0.826, 0.832] | 0.840 [0.837, 0.843] | 0.861 [0.858, 0.864] |
| nDCG, full list, published gains | 0.714 [0.711, 0.717] | 0.809 [0.806, 0.813] | 0.820 [0.816, 0.823] | 0.843 [0.839, 0.846] |

The dataset's authors report 0.83 for their fine-tuned models, across three languages. Their
script swaps the gains of two labels, which the last row copies
([decision 10](docs/DECISIONS.md)).

Reproduce with `uv run python benchmarks/tune_bm25.py` (builds eight indexes, needs 12 GB of
memory, or 6 GB with `--builders 1`), then `uv run python benchmarks/bm25_baseline.py`.

## HNSW against FAISS

![Recall against queries per second for this project and FAISS](benchmarks/results/hnsw_curve.svg)

At 0.955 recall@10, this project's HNSW answers 1,028 queries per second on one thread. FAISS
answers 1,203 at 0.956, and exact search 5.5. Same vectors, same settings (m = 16,
ef_construction = 200), 2,000 dev queries. Reproduce with `uv run python benchmarks/hnsw_curve.py`
(about 45 minutes), then `uv run python benchmarks/product_retrieval.py`.

## BM25 index size and speed

| Postings | Build time | Peak memory | Size on disk | Query p50 | Query p99 |
|---|---|---|---|---|---|
| 19,669,341 | 34.6 s | 1.1 GB | 147 MB | 3.6 ms | 13.1 ms |

Single process, Intel Xeon at 2.10 GHz. Query times cover 500 dev queries, scoring and top 10 only,
with no server.

## Docs

- [Plan](docs/PLAN.md)
- [Decision log](docs/DECISIONS.md)
- [Findings log](docs/FINDINGS.md)
- [Bug diary](docs/BUG_DIARY.md)
- [BM25 by hand](docs/bm25-trace.md)
- [nDCG by hand](docs/ndcg-trace.md)
- [HNSW by hand](docs/hnsw-trace.md)
- [Fusion and re-ranking by hand](docs/fusion-trace.md)

Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache-2.0).
