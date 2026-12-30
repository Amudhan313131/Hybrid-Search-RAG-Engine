# Plan

Target: finished by June 2027. A milestone counts as done only when its test passes.

This is a system, not a consumer app. It has four deliverables:

1. **Engine** (the core): a Python package with the BM25 index, HNSW index, re-ranker and RAG pipeline.
2. **Service**: a FastAPI server with `/search` (query to ranked results) and `/ask` (question to cited answer), started with one Docker command.
3. **Evaluation**: scripts that run every benchmark and regenerate every chart.
4. **Demo page**: one minimal web page, built last.

## Part 1: product search (ESCI, US locale)

| # | Target | Milestone | Done when |
|---|---|---|---|
| 1 | early Jan | Data loading and BM25 inverted index | Row counts match the dataset's published table. BM25 scores match both a brute-force scorer and the `bm25s` library. The full 1.2M-product index builds and answers queries. |
| 2 | mid Jan | Evaluation harness and BM25 baseline | nDCG and recall@k match a reference implementation. One command prints the BM25 results. `k1`, `b` and text fields are tuned on a dev split of train, never on test. |
| 3 | mid Feb | HNSW index and dense retrieval | A recall@10 against QPS curve is measured against exact search and FAISS on the same vectors, reaching recall@10 of at least 0.95 at some setting. |
| 4 | early Mar | Fusion and cross-encoder re-ranker | Ablation table with BM25, dense, fused, and fused + re-ranker, with confidence intervals. The re-ranker is trained on train queries only. |
| 5 | late Mar | FastAPI, Docker, benchmarks | `docker compose up` serves `/search`. A script regenerates every chart. p50 and p99 latency are measured under load, with hardware stated. |

## Part 2: cited answers over filings

| # | Target | Milestone | Done when |
|---|---|---|---|
| 6 | mid Apr | PDF parsing, chunking, incremental updates | Every FinanceBench evidence page can be traced to chunks. Add, update and delete give the same results as a full rebuild. |
| 7 | early May | Retrieval evaluation | Page-level recall@k with confidence intervals on FinanceBench and a second dataset. Ablations: chunk size, hybrid or vector only, re-ranker. |
| 8 | late May | Answers with citations and abstention | `/ask` runs in the same Docker service. Every citation resolves to a passage. Correctness, faithfulness, citation accuracy, abstention, cost and latency are reported. The automatic judge is checked against hand labels. |
| 9 | early June | Write-up | Failure analysis, architecture diagram, blog post, known limitations. A clean clone runs in one command. |

## Final: demo page

| # | Target | Milestone | Done when |
|---|---|---|---|
| 10 | mid June | Minimal demo page. Not started until milestones 1 to 9 are done. | Started by the same Docker command. The search box shows ranked results from `/search`. The ask box shows an answer from `/ask` with its cited passages highlighted, and a clear "I don't know" when it abstains. A browser test covers all three. The GIF is recorded from the running system and is in the README and on the portfolio site. |

The page only calls the API and holds no search logic. Hosting it on Hugging Face Spaces is optional.

Optional afterwards: prompt-injection test, Rust indexes.

If time runs short, drop query rewriting first, then the second QA dataset's ablations.
Never drop evaluation.

## Repository structure

Folders are added when a milestone needs them.

```
src/hybridsearch/
  tokenize.py         text to terms                         M1
  inverted_index.py   postings: build, save, load           M1
  bm25.py             scoring and top-k                     M1
  esci.py             dataset download and loading          M1
  cli.py              download, build, search               M1
  evaluation/         metrics, confidence intervals         M2
  hnsw.py             vector index                          M3
  encoder.py          text to vectors                       M3
  fusion.py           combine ranked lists                  M4
  rerank.py           cross-encoder                         M4
  api.py              FastAPI                               M5
  rag/                parse, chunk, generate, cite          M6-M8
web/                  demo page                             M10
benchmarks/           scripts that produce every number     M2 on
tests/
docs/                 plan, decision log, bug diary, worked traces
```
