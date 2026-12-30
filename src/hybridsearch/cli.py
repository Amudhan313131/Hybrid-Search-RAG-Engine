"""Command line entry point: download the data, build the index, search it."""

import argparse
import json
import time
from pathlib import Path

from hybridsearch import esci
from hybridsearch.bm25 import BM25
from hybridsearch.inverted_index import InvertedIndex, build_index
from hybridsearch.tokenize import tokenize

RAW_DIR = Path("data/raw")
INDEX_DIR = Path("artifacts/bm25")


def build(raw_dir: Path, index_dir: Path) -> None:
    start = time.perf_counter()
    products = esci.iter_products(raw_dir / esci.PRODUCTS)
    index = build_index((p.product_id, tokenize(p.text)) for p in products)
    seconds = time.perf_counter() - start
    index.save(index_dir)
    stats = {
        "documents": index.n_docs,
        "terms": len(index.vocab),
        "postings": index.n_postings,
        "tokens": int(index.doc_lens.sum()),
        "build_seconds": round(seconds, 1),
        "bytes_on_disk": sum(
            f.stat().st_size for f in index_dir.iterdir() if f.name != "stats.json"
        ),
    }
    (index_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def search(index_dir: Path, query: str, k: int) -> None:
    index = InvertedIndex.load(index_dir)
    engine = BM25(index)
    start = time.perf_counter()
    hits = engine.search(tokenize(query), k)
    ms = (time.perf_counter() - start) * 1000
    for rank, hit in enumerate(hits, 1):
        print(f"{rank:2}  {hit.score:7.3f}  {index.external_ids[hit.doc_id]}")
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
        build(args.raw_dir, args.index_dir)
    else:
        search(args.index_dir, args.query, args.k)


if __name__ == "__main__":
    main()
