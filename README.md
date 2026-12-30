# Hybrid Search & RAG Engine

Product search with BM25, HNSW and a learned re-ranker, followed by cited question answering over
financial filings. The indexes are written from scratch.

**Status: milestone 1 of 10.** The BM25 index works. Search quality has not been measured yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/), about 2 GB of disk and 6 GB of free memory.

```bash
uv sync
uv run hybridsearch download
uv run hybridsearch build
uv run hybridsearch search "usb c cable 6ft"
```

Tests: `uv run pytest`

## Index size and build time

| Products | Postings | Build time | Peak memory | Size on disk |
|---|---|---|---|---|
| 1,215,854 | 124,520,016 | 186 s | 5.4 GB | 786 MB |

One run, single process, Intel Xeon at 2.10 GHz.

## Docs

- [Plan](docs/PLAN.md)
- [Decision log](docs/DECISIONS.md)
- [Bug diary](docs/BUG_DIARY.md)
- [BM25 by hand](docs/bm25-trace.md)

Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache-2.0).
