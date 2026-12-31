"""Command line entry point: download the data, build the index, search it."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from hybridsearch import esci
from hybridsearch.product_search import (
    IndexConfig,
    ProductSearch,
    QueryConfig,
    build_product_index,
)

RAW_DIR = Path("data/raw")
INDEX_DIR = Path("artifacts/bm25")
VECTOR_DIR = Path("artifacts/vectors")
HNSW_DIR = Path("artifacts/hnsw")
SERVICE_DIR = Path("artifacts/service")
FILINGS_DIR = Path("data/filings")
FINQA_DIR = Path("data/finqa")
FILING_INDEX_DIR = Path("artifacts/filings")


def search(index_dir: Path, query: str, k: int) -> None:
    engine = ProductSearch.load(index_dir, QueryConfig())
    start = time.perf_counter()
    hits = engine.search(query, k)
    ms = (time.perf_counter() - start) * 1000
    for rank, (hit, product_id) in enumerate(zip(hits, engine.product_ids(hits), strict=True), 1):
        print(f"{rank:2}  {hit.score:7.3f}  {product_id}")
    print(f"{len(hits)} hits in {ms:.1f} ms")


def search_vectors(index_dir: Path, vector_dir: Path, hnsw_dir: Path, query: str, k: int) -> None:
    from hybridsearch.encoder import Encoder, EncoderConfig
    from hybridsearch.hnsw import HNSW

    external_ids = json.loads((index_dir / "external_ids.json").read_text())
    hnsw = HNSW.load(hnsw_dir, np.load(vector_dir / "products.npy", mmap_mode="r"))
    vector = Encoder(EncoderConfig()).encode_queries([query])[0]
    for rank, hit in enumerate(hnsw.search(vector, k), 1):
        print(f"{rank:2}  {hit.score:7.3f}  {external_ids[hit.doc_id]}")


def build_hnsw(vector_dir: Path, hnsw_dir: Path) -> None:
    from hybridsearch.hnsw import HNSW

    vectors = np.load(vector_dir / "products.npy")
    HNSW.build(vectors, progress=lambda n: print(f"{n:,} / {len(vectors):,} products")).save(
        hnsw_dir
    )


def embed(raw_dir: Path, index_dir: Path, vector_dir: Path, bf16: bool) -> None:
    from hybridsearch.encoder import Encoder, EncoderConfig, embed_products  # heavy, optional

    n_docs = json.loads((index_dir / "stats.json").read_text())["documents"]
    embed_products(raw_dir, vector_dir, Encoder(EncoderConfig(), bf16), n_docs)


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from hybridsearch.api import create_app
    from hybridsearch.bundle import fetch
    from hybridsearch.hybrid import HybridSearch

    folder = fetch(args.service_dir, args.bundle_url)
    load_answerer = None
    if os.environ.get("ANTHROPIC_API_KEY"):
        filings = _fetch_filings(args)
        load_answerer = lambda: _open_answerer(filings, args.threads)  # noqa: E731
    else:
        print("ANTHROPIC_API_KEY is not set, so /ask is off")
    app = create_app(
        lambda: HybridSearch.load(folder, args.threads),
        args.parallel,
        load_answerer=load_answerer,
    )
    uvicorn.run(app, host=args.host, port=args.port)


def _fetch_filings(args: argparse.Namespace) -> Path:
    from hybridsearch.bundle import FILINGS_MANIFEST, fetch

    return fetch(args.service_dir, args.bundle_url, manifest_file=FILINGS_MANIFEST)


def _open_answerer(folder: Path, threads: int):
    from hybridsearch.rag.claude import ANSWER_MODEL, Claude
    from hybridsearch.rag.service import open_answerer

    return open_answerer(folder, threads, Claude(ANSWER_MODEL))


def ask(args: argparse.Namespace) -> None:
    """Asks the published index of 358 filings."""
    answer = _open_answerer(_fetch_filings(args), os.cpu_count() or 1).ask(args.question)
    print(answer.text or f"No answer: {answer.reason}")
    for number, cited in enumerate(answer.citations, 1):
        print(f'[{number}] {cited.doc_id} page {cited.page + 1}: "{cited.quote}"')
    if answer.reply:
        print(f"${answer.reply.cost_usd:.4f}")


def _open_filings(args: argparse.Namespace):
    from hybridsearch.bundle import fetch
    from hybridsearch.onnx_models import OnnxPassageEncoder
    from hybridsearch.rag.filing_index import FilingIndex

    models = fetch(args.service_dir, args.bundle_url, only="encoder/")
    encoder = OnnxPassageEncoder(models / "encoder", os.cpu_count() or 1)
    return FilingIndex(args.filing_index_dir, encoder)


def index_filings(args: argparse.Namespace) -> None:
    def report(doc_id: str, action: str) -> None:
        print(f"{time.perf_counter() - start:7.1f} s  {action:9}  {doc_id}", flush=True)

    index = _open_filings(args)
    start = time.perf_counter()
    index.sync(args.pdf_dir, report)
    print(f"{sum(len(s.chunks) for s in index.segments):,} chunks of {len(index.segments)} filings")


def search_filings(args: argparse.Namespace) -> None:
    from hybridsearch.rag.financebench import load_filings
    from hybridsearch.rag.search import FilingSearch, Scope

    # Company and year are only known for FinanceBench's filings, so other PDFs are all searched.
    known = load_filings(FILINGS_DIR)
    index = _open_filings(args)
    scope = Scope(known) if all(s.doc_id in known for s in index.segments) else None
    search = FilingSearch(index, scope)
    for rank, passage in enumerate(search.search(args.query, args.k), 1):
        start = " / ".join(passage.text.splitlines())[:100]
        print(f"{rank:2}  {passage.score:7.3f}  {passage.doc_id} page {passage.page + 1}: {start}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybridsearch")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--vector-dir", type=Path, default=VECTOR_DIR)
    parser.add_argument("--hnsw-dir", type=Path, default=HNSW_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the ESCI dataset (about 1.2 GB)")
    commands.add_parser("build", help="build the BM25 index")
    embed_parser = commands.add_parser("embed", help="encode every product as a vector")
    embed_parser.add_argument(
        "--bf16",
        action="store_true",
        help="faster on CPUs with AMX or AVX512-BF16, slower elsewhere",
    )
    commands.add_parser("build-hnsw", help="build the vector index")
    search_parser = commands.add_parser("search", help="run one query")
    search_parser.add_argument("query")
    search_parser.add_argument("-k", type=int, default=10)
    search_parser.add_argument("--vector", action="store_true", help="use HNSW, not BM25")
    fetch_parser = commands.add_parser("fetch", help="download the prebuilt indexes and models")
    serve_parser = commands.add_parser("serve", help="run the API, fetching first")
    filings_download_parser = commands.add_parser(
        "download-filings", help="fetch FinanceBench and its PDFs (160 MB)"
    )
    filings_download_parser.add_argument(
        "--all", action="store_true", help="all 360 filings (700 MB), not only the 84 needed"
    )
    filings_download_parser.add_argument(
        "--finqa", action="store_true", help="the pages and questions used for tuning (600 MB)"
    )
    index_parser = commands.add_parser(
        "index-filings", help="make the filing index match a folder of PDFs"
    )
    index_parser.add_argument("--pdf-dir", type=Path, default=FILINGS_DIR / "pdfs")
    filing_parser = commands.add_parser("search-filings", help="find passages in the filings")
    filing_parser.add_argument("query")
    filing_parser.add_argument("-k", type=int, default=10)
    ask_parser = commands.add_parser("ask", help="answer a question from the published filings")
    ask_parser.add_argument("question")
    for filings_parser in (index_parser, filing_parser):
        filings_parser.add_argument("--filing-index-dir", type=Path, default=FILING_INDEX_DIR)
    for service_parser in (fetch_parser, serve_parser, index_parser, filing_parser, ask_parser):
        service_parser.add_argument("--service-dir", type=Path, default=SERVICE_DIR)
        service_parser.add_argument(
            "--bundle-url",
            default=os.environ.get("HYBRIDSEARCH_BUNDLE_URL"),
            help="download from here, not GitHub",
        )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--parallel", type=int, default=os.cpu_count(), help="searches run at once"
    )
    serve_parser.add_argument(
        "--threads", type=int, default=os.cpu_count(), help="re-ranking threads, shared"
    )
    args = parser.parse_args()

    if args.command == "download":
        esci.download(args.raw_dir)
    elif args.command == "build":
        stats = build_product_index(args.raw_dir, args.index_dir, IndexConfig())
        print(json.dumps(stats, indent=2))
    elif args.command == "embed":
        embed(args.raw_dir, args.index_dir, args.vector_dir, args.bf16)
    elif args.command == "build-hnsw":
        build_hnsw(args.vector_dir, args.hnsw_dir)
    elif args.command == "fetch":
        from hybridsearch.bundle import fetch

        print(fetch(args.service_dir, args.bundle_url))
        print(_fetch_filings(args))
    elif args.command == "download-filings":
        from hybridsearch.rag import financebench, t2ragbench

        if args.finqa:
            t2ragbench.download(FINQA_DIR)
        else:
            financebench.download(FILINGS_DIR, args.all)
    elif args.command == "index-filings":
        index_filings(args)
    elif args.command == "search-filings":
        search_filings(args)
    elif args.command == "ask":
        ask(args)
    elif args.command == "serve":
        serve(args)
    elif args.vector:
        search_vectors(args.index_dir, args.vector_dir, args.hnsw_dir, args.query, args.k)
    else:
        search(args.index_dir, args.query, args.k)


if __name__ == "__main__":
    main()
