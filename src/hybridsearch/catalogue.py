"""What each product is called, looked up by doc id.

Kept in an Arrow file that is memory-mapped: the text stays on disk until it is needed, and it
never becomes 1.2 million Python objects for the garbage collector to scan.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hybridsearch import esci

_FIELDS = ("product_id", "product_title", "product_brand", "product_color")


@dataclass(frozen=True)
class CatalogueEntry:
    product_id: str
    title: str
    brand: str | None
    color: str | None

    @property
    def text(self) -> str:
        """The text the models see."""
        return esci.join_fields((self.title, self.brand, self.color))


def build_catalogue(products: Path, output: Path, locale: str = "us") -> None:
    """Write one locale's products in file order, which is also doc id order."""
    table = pq.read_table(products, columns=["product_locale", *_FIELDS])
    table = table.filter(pc.equal(table["product_locale"], locale)).select(_FIELDS)
    table = table.replace_schema_metadata(None).combine_chunks()
    with pa.ipc.new_file(output, table.schema) as writer:
        writer.write_table(table)


class Catalogue:
    def __init__(self, path: Path):
        self._table = pa.ipc.open_file(pa.memory_map(str(path))).read_all()

    def __len__(self) -> int:
        return len(self._table)

    def get(self, doc_ids: Sequence[int]) -> list[CatalogueEntry]:
        rows = self._table.take(pa.array(doc_ids, type=pa.int64())).to_pylist()
        return [CatalogueEntry(*(row[f] for f in _FIELDS)) for row in rows]
