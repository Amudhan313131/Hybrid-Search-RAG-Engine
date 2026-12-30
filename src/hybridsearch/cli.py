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
    app = create_app(lambda: HybridSearch.load(folder, args.threads), args.parallel)
    uvicorn.run(app, host=args.host, port=args.port)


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
    serve_parser = commands.add_parser("serve", help="run the search API, fetching first")
    for service_parser in (fetch_parser, serve_parser):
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
    elif args.command == "serve":
        serve(args)
    elif args.vector:
        search_vectors(args.index_dir, args.vector_dir, args.hnsw_dir, args.query, args.k)
    else:
        search(args.index_dir, args.query, args.k)


if __name__ == "__main__":
    main()
