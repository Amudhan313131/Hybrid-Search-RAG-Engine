# Hybrid Search & RAG Engine

Product search with BM25, HNSW and a learned re-ranker, followed by cited question answering over
financial filings. The indexes are written from scratch.

**Status: milestone 9 of 10.** Product search is finished: BM25 and vector search are fused, a trained
re-ranker reorders the top 50, and an API serves the result. For the filings, PDFs are parsed,
chunked and searched, and a language model answers from the pages found, with quotes that are checked
against the page. The write-up is being finished, and a demo page is next.

New here? Read [how it was built, step by step](docs/HOW-IT-WAS-BUILT.md), in plain words, or
[where it fails, and why](docs/FAILURES.md).

**Headline, products:** nDCG@10 of 0.349 against 0.288 for tuned BM25, searching 1.2 million products for 8,956
unseen test queries. The files the service runs score 0.348.

**Headline, filings:** 0.64 [0.47, 0.85] of 50 test questions about 358 company filings are answered
correctly, 0.14 wrongly, and the rest are not answered. All 15 questions that the filings cannot answer were
refused.

## Run it

Needs Docker, 5 GB of disk for the indexes and 1 GB for the image. The first start downloads 1.5 GB.

```bash
docker compose up
```

After a `git pull`, use `docker compose up --build`. Docker otherwise keeps running the old version.

```bash
curl "localhost:8000/search?q=red+running+shoes&k=5"
```

`k` is the number of results, up to 100. Add `rerank=false` for faster, less accurate results. The
API's own documentation is at `localhost:8000/docs`.

To ask questions about the filings, put an Anthropic API key in a file called `.env`, as
`ANTHROPIC_API_KEY=...`, and start the service again. It downloads another 0.4 GB once. Each question costs
about $0.003.

```bash
curl localhost:8000/ask -H "content-type: application/json" \
  -d '{"question": "What was the FY2018 capital expenditure for 3M?"}'
```

The reply has the answer, and for every citation the filing, the page and the quoted words. `answer` is
`null` if the filings do not support one.

## Architecture

```mermaid
flowchart TB
    subgraph products["Products: /search"]
        direction TB
        Q["Query"] --> B["BM25<br/>top 1,000"]
        Q --> E["Encoder<br/>bge-small"] --> H["HNSW<br/>top 1,000"]
        PI[("1.2 million products<br/>inverted index, HNSW graph")] -.-> B
        PI -.-> H
        B --> F["Fuse scores<br/>0.6 and 0.4"]
        H --> F
        F --> R["Re-rank the top 50<br/>trained cross-encoder"] --> A["Ranked products"]
    end
    subgraph filings["Filings: /ask"]
        direction TB
        U["Question"] --> S["Pick filings by<br/>company and year"] --> X["BM25 and vectors<br/>20 best pages"]
        DI[("358 PDFs, parsed<br/>chunks with page numbers")] -.-> X
        X --> L["Language model<br/>answers and quotes"] --> C{"Is a quote<br/>on its page?"}
        C -- yes --> G["Answer with<br/>citations"]
        C -- no --> N["No answer"]
        L -- not in the pages --> N
    end
```

One FastAPI service in one container answers both. The indexes are built beforehand, published as GitHub
releases, and checked against checksums in this repository when they are downloaded.

The inverted index, BM25, HNSW, fusion, PDF table parsing and citation check are this project's own code.
The encoder, the re-ranker's base model and the language model are not.

## Latency under load

![p50 and p99 latency by requests per second](benchmarks/results/load_test.svg)

| Requests per second | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| p50 | 113 ms | 108 ms | 105 ms | 111 ms | 121 ms | 137 ms |
| p99 | 210 ms | 203 ms | 228 ms | 245 ms | 317 ms | 433 ms |

The most it answered was 15.5 searches per second, or 74.2 without the re-ranker. Measured on the
Docker container with 4 cores of an Intel Xeon at 2.10 GHz, 500 dev queries for each column. Requests
arrive at random moments, and the load generator ran on the same 4 cores. Reproduce with
`uv run python benchmarks/load_test.py docker --rates 2 4 6 8 10 12` while the container is running.

## What each component adds

ESCI test split, 8,956 English queries, searching all 1,215,854 products. Brackets are 95% bootstrap
confidence intervals. All settings and the re-ranker's training used train queries only.

![nDCG@10 for each combination of components](benchmarks/results/ablation.svg)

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

The ablation ran the models in PyTorch. The service uses smaller 8-bit weights, which changed
nDCG@10 by -0.0005 [-0.0011, 0.0001] on the same queries.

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

## Filings: finding the page with the answer

```bash
uv sync --extra filings
uv run hybridsearch download-filings
uv run hybridsearch index-filings
uv run hybridsearch search-filings "What was 3M's capital expenditure in FY2018?"
```

The first run downloads 84 company filings (12,013 pages) and takes about 24 minutes to index them on
4 cores. After that, `index-filings` only touches PDFs that were added, changed or removed.

- **Tables keep their structure.** A row is stored as `Net income | $5,363 | $4,869`, and a table that
  is split repeats its column titles in every part.
- **Every chunk belongs to one page**, so it can be cited. All 168 pages that
  [FinanceBench](https://github.com/patronus-ai/financebench) uses as evidence can be traced to chunks.
- **Updates are exact.** After deleting, replacing and re-adding filings, all 150 questions return the
  same top 100 with the same scores as an index built from scratch.

- **Only the right filings are searched.** A company repeats nearly the same sentences every year, so
  the search first picks filings by the company and year in the question.

![Recall@5 with and without choosing filings first](benchmarks/results/filing_retrieval.svg)

Recall@k is the share of evidence pages in the top k. Brackets are 95% intervals that resample whole
documents.

| Test questions | FinanceBench, recall@5 | FinanceBench, recall@10 | FinQA, recall@5 |
|---|---|---|---|
| BM25 | 0.270 [0.170, 0.391] | 0.380 [0.275, 0.511] | 0.949 [0.933, 0.965] |
| Vectors | 0.550 [0.367, 0.729] | 0.660 [0.461, 0.848] | 0.923 [0.904, 0.942] |
| **BM25 + vectors (used)** | **0.510 [0.381, 0.655]** | 0.670 [0.535, 0.812] | 0.960 [0.946, 0.973] |
| The same + web-search re-ranker | 0.570 [0.472, 0.683] | 0.700 [0.576, 0.833] | 0.970 [0.957, 0.982] |
| The same + re-ranker trained on FinQA | 0.550 [0.442, 0.679] | 0.680 [0.532, 0.833] | 0.977 [0.967, 0.988] |

FinanceBench: 50 questions about 15 companies, over 358 filings. FinQA (from
[T²-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench)): 1,146 questions over 2,789 pages.
With 50 questions, only BM25 is clearly different from the row in bold.

- **Settings were tuned on FinQA first, and that failed.** They found 0.989 of the pages there and
  0.237 on all of FinanceBench. FinQA's questions share words with the page, real questions do not.
- **So FinanceBench was split by company.** 100 questions were used to find and fix the problems. The
  other 50 were scored again only after the settings were fixed. They were part of the failed first
  run, but nobody read them or tuned on them.
- **Re-ranking is left out**, because it did not help on the 100 dev questions.
- **What still goes wrong** is mostly the page, not the filing. A question about gross margin needs
  the income statement but does not say so.

Reproduce with `uv run python benchmarks/filing_retrieval.py`. It first needs the steps under
[Build everything yourself](#build-everything-yourself). How it works:
[from a PDF table to an updated index, by hand](docs/filings-trace.md).

## Filings: answering with citations

Claude Haiku 5.5 reads the 20 best pages and has to quote them. Code checks that every quote is on its page,
and an answer without a valid quote is not given. Claude Sonnet 5.6 grades the answers.

| 50 test questions, asked once | |
|---|---|
| **Correct** | **0.64 [0.471, 0.848]** (32 correct, 7 wrong, 11 not answered) |
| Correct, of those answered | 0.821 [0.692, 0.941] |
| Every statement supported by the cited pages | 0.949 [0.872, 1.000] of answers |
| Cites a page that the dataset lists as evidence | 0.821 [0.684, 0.944] of answers |
| Questions without an answer that were refused | 15 of 15 |
| Cost per question | $0.0032 |
| Time of the language model | p50 3.0 s, p95 7.2 s |

- **The grades are checked.** I labelled the same 39 answers without seeing the judge's verdicts. We agreed
  on 33, a Cohen's kappa of 0.41, which is moderate. The judge accepted 32 and I accepted 34.
- **Dev was better**, 0.77 on 100 questions. The setting was chosen there, and the test score is the one to
  trust.
- **Most refusals are not the search's fault.** In 6 of the 11, the right pages were given. Three questions use
  another name for the fiscal year than the company does, and for three the right answer was "none".
- **Rewriting the question with the model first** found more pages (0.87 against 0.68 of dev questions had all
  their evidence), but the answers scored no better, so it is not used.

Each wrong answer is explained in the [findings](docs/FINDINGS.md). Reproduce with
`uv run --env-file .env python benchmarks/answers.py test --pages 20 --faithful`. Answering
costs about $0.21, and grading is extra.

## Known limits

The [failure analysis](docs/FAILURES.md) counts these and shows examples.

- Questions whose right answer is "none" are often refused, and so are questions that name a fiscal year
  differently from the company.
- The answers were graded by one model and checked by one person.

- Scanned pages are not read. In 84 filings that is 40 pages, all of them exhibits.
- When a table's column titles are stacked over several lines, they can be listed above the table
  instead of over their columns.
- For filings, a company is only recognised by its usual name, not by "JnJ". A wrong year in the
  question hides the right filing.
- Product search does not correct spelling, and reads limits such as "under 5 dollars" or "without" as
  ordinary words.
- For products, only a third of the top 10 has a label, so true quality is not known.
- US English products only.
- The service was not tested on ARM, or on older CPUs without VNNI instructions, where 8-bit models
  can lose more accuracy.
- Large groups of identical vectors reduce HNSW's recall ([decision 15](docs/DECISIONS.md)).

## Build everything yourself

Needs [uv](https://docs.astral.sh/uv/), 20 GB of disk and 12 GB of memory. On a 4-core server CPU,
encoding the products took about 40 minutes, training 58 and the ablation about 30. Leave out
`--bf16` if your CPU has neither AMX nor AVX512-BF16.

```bash
uv sync --extra encoder --extra service
uv run hybridsearch download
uv run hybridsearch build
uv run hybridsearch embed --bf16
uv run hybridsearch build-hnsw
uv run python benchmarks/tune_bm25.py
uv run python benchmarks/train_reranker.py --bf16
uv run python benchmarks/tune_hybrid.py --bf16
uv run python benchmarks/hybrid_ablation.py --bf16
uv run python scripts/make_bundle.py search-v1
```

Then serve your own build without Docker:

```bash
uv run hybridsearch serve --bundle-url "file://$PWD/artifacts/release/search-v1"
```

The filings benchmark needs another 4 GB. Training its re-ranker took 36 minutes and indexing all
filings about an hour.

```bash
uv sync --extra encoder --extra service --extra filings
uv run hybridsearch fetch
uv run hybridsearch download-filings
uv run hybridsearch download-filings --all
uv run hybridsearch download-filings --finqa
uv run python scripts/make_filing_models.py
uv run python benchmarks/tune_filing_search.py
uv run python benchmarks/train_filing_reranker.py --bf16
uv run python scripts/make_filing_models.py
uv run python benchmarks/tune_filing_reranker.py
uv run python benchmarks/tune_filing_scope.py
uv run python benchmarks/filing_retrieval.py
```

Redraw the charts from the saved results with `uv run python benchmarks/charts.py`. Run the tests
with `uv run pytest`.

## Docs

- [How it was built, step by step](docs/HOW-IT-WAS-BUILT.md)
- [Plan](docs/PLAN.md)
- [Decision log](docs/DECISIONS.md)
- [Findings log](docs/FINDINGS.md)
- [Bug diary](docs/BUG_DIARY.md)
- [Where it fails, and why](docs/FAILURES.md)
- [BM25 by hand](docs/bm25-trace.md)
- [nDCG by hand](docs/ndcg-trace.md)
- [HNSW by hand](docs/hnsw-trace.md)
- [Fusion and re-ranking by hand](docs/fusion-trace.md)
- [From a PDF table to an updated index, by hand](docs/filings-trace.md)

Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache-2.0),
[FinanceBench](https://github.com/patronus-ai/financebench) (CC BY-NC 4.0) and
[T²-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (CC BY 4.0). None of it is
stored in this repository.
