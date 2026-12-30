from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from hybridsearch import esci

RAW_DIR = Path(__file__).parents[1] / "data/raw"


def test_iter_products_filters_locale_and_skips_missing_fields(tmp_path):
    rows = [
        {"product_id": "A", "product_locale": "us", "title": "Red shoes", "brand": None},
        {"product_id": "B", "product_locale": "es", "title": "Zapatos", "brand": "X"},
        {"product_id": "C", "product_locale": "us", "title": "Lamp", "brand": "Acme"},
    ]
    path = tmp_path / "products.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    products = list(esci.iter_products(path, fields=("title", "brand")))
    assert products == [esci.Product("A", "Red shoes"), esci.Product("C", "Lamp \n Acme")]


def test_download_rejects_a_file_with_the_wrong_checksum(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "f.parquet").write_bytes(b"corrupted")
    monkeypatch.setattr(esci, "BASE_URL", source.as_uri())
    monkeypatch.setattr(esci, "SHA256", {"f.parquet": "0" * 64})
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        esci.download(tmp_path / "raw")
    assert not (tmp_path / "raw/f.parquet").exists()


@pytest.mark.skipif(not (RAW_DIR / esci.EXAMPLES).exists(), reason="dataset not downloaded")
@pytest.mark.parametrize(
    ("split", "queries", "judgements"), [("train", 20_888, 419_653), ("test", 8_956, 181_701)]
)
def test_task_1_counts_match_the_published_table(split, queries, judgements):
    table = esci.load_judgements(RAW_DIR / esci.EXAMPLES, split)
    assert len(table) == judgements
    assert pc.count_distinct(table["query_id"]).as_py() == queries
