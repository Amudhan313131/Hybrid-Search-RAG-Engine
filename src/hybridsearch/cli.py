"""Command line entry point: download the data, build the index, search it."""

import argparse
import json
import time
from pathlib import Path

from hybridsearch import esci
from hybridsearch.product_search import (
    IndexConfig,
    ProductSearch,
    QueryConfig,
    build_product_index,
)

RAW_DIR = Path("data/raw")
INDEX_DIR = Path("artifacts/bm25")


def search(index_dir: Path, query: str, k: int) -> None:
    engine = ProductSearch.load(index_dir, QueryConfig())
    start = time.perf_counter()
    hits = engine.search(query, k)
    ms = (time.perf_counter() - start) * 1000
    for rank, (hit, product_id) in enumerate(zip(hits, engine.product_ids(hits), strict=True), 1):
        print(f"{rank:2}  {hit.score:7.3f}  {product_id}")
    print(f"{len(hits)} hits in {ms:.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybridsearch")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the ESCI dataset (about 1.2 GB)")
    commands.add_parser("build", help="build the BM25 index")
    search_parser = commands.add_parser("search", help="run one query")
    search_parser.add_argument("query")
    search_parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    if args.command == "download":
        esci.download(args.raw_dir)
    elif args.command == "build":
        stats = build_product_index(args.raw_dir, args.index_dir, IndexConfig())
        print(json.dumps(stats, indent=2))
    else:
        search(args.index_dir, args.query, args.k)


if __name__ == "__main__":
    main()
