"""Download and read Amazon's Shopping Queries Dataset (ESCI).

https://github.com/amazon-science/esci-data (Apache-2.0)
"""

import hashlib
import shutil
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Pinned so that a change upstream cannot silently change our numbers. The hashes are
# the ones in the Git LFS pointer files at this commit.
COMMIT = "7916cdf6ab75a462e77f20ab40428a10923998d5"
BASE_URL = (
    f"https://media.githubusercontent.com/media/amazon-science/esci-data/{COMMIT}"
    "/shopping_queries_dataset"
)
EXAMPLES = "shopping_queries_dataset_examples.parquet"
PRODUCTS = "shopping_queries_dataset_products.parquet"
SHA256 = {
    EXAMPLES: "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    PRODUCTS: "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}

TEXT_FIELDS = (
    "product_title",
    "product_brand",
    "product_color",
    "product_bullet_point",
    "product_description",
)


@dataclass(frozen=True)
class Product:
    product_id: str
    text: str


def download(raw_dir: Path) -> None:
    """Fetch the dataset (about 1.2 GB), skipping files that are already correct."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = raw_dir / name
        if path.exists() and _sha256(path) == expected:
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading")
        partial = path.with_suffix(".partial")
        with urllib.request.urlopen(f"{BASE_URL}/{name}") as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        actual = _sha256(partial)
        if actual != expected:
            raise RuntimeError(f"{name}: checksum mismatch, expected {expected}, got {actual}")
        partial.rename(path)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def join_fields(parts: Iterable[str | None]) -> str:
    """One text from several fields. The models were trained on exactly this format."""
    return " \n ".join(p for p in parts if p)


def iter_products(
    path: Path, locale: str = "us", fields: tuple[str, ...] = TEXT_FIELDS
) -> Iterator[Product]:
    """Stream one locale's products, joining the chosen text fields.

    Reads in batches because the whole table does not fit comfortably in laptop memory.
    """
    columns = ["product_id", "product_locale", *fields]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=columns):
        batch = batch.filter(pc.equal(batch["product_locale"], locale))
        texts = zip(*(batch[f].to_pylist() for f in fields), strict=True)
        for product_id, parts in zip(batch["product_id"].to_pylist(), texts, strict=True):
            yield Product(product_id, join_fields(parts))


def load_judgements(path: Path, split: str, locale: str = "us") -> pa.Table:
    """Load Task 1 (query-product ranking) labels: the reduced set of harder queries."""
    return pq.read_table(
        path,
        columns=["query_id", "query", "product_id", "esci_label"],
        filters=[
            ("small_version", "=", 1),
            ("product_locale", "=", locale),
            ("split", "=", split),
        ],
    )
