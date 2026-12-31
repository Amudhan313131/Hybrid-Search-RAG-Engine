"""Put the filing index and its encoder together for a release, separate from the products.

Needs scripts/make_filing_models.py and `hybridsearch download-filings --all`. If the index of all
filings is not there yet, it is built first, which takes about two hours on 4 cores. Files to
upload go to artifacts/release/<version>, and the list of them to src/hybridsearch/filings.json.
"""

import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
from make_bundle import compress_all

sys.path.insert(0, "benchmarks")
from filings_common import ENCODER, FILINGS, open_index  # noqa: E402

from hybridsearch.bundle import FILINGS_MANIFEST  # noqa: E402
from hybridsearch.rag import service  # noqa: E402
from hybridsearch.rag.financebench import load_filings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release tag, for example filings-v1")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    work = args.artifacts / "filings-bundle"
    release = args.artifacts / "release" / args.version
    for folder in (work, release):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)

    index = open_index(FILINGS / "all-pdfs")
    small = work / "small"
    small.mkdir()
    for path in index.folder.glob("*.npz"):
        with np.load(path) as segment:
            arrays = dict(segment)
        arrays["vectors"] = arrays["vectors"].astype(np.float16)  # halves the download
        np.savez(small / path.name, **arrays)
    with tarfile.open(work / f"{service.INDEX}.tar", "w") as tar:
        for path in sorted(small.iterdir()):
            tar.add(path, path.name, filter=_anonymous)
    shutil.rmtree(small)

    shutil.copytree(ENCODER, work / service.ENCODER)
    indexed = {segment.doc_id for segment in index.segments}
    known = {d: [f.company, f.year] for d, f in load_filings(FILINGS).items() if d in indexed}
    assert set(known) == indexed
    (work / service.FILINGS).write_text(json.dumps(known, indent=0, sort_keys=True))
    compress_all(work, release, args.version, FILINGS_MANIFEST)


def _anonymous(entry: tarfile.TarInfo) -> tarfile.TarInfo:
    """Leaves out who made the file and when, so the same index gives the same checksum."""
    entry.uid = entry.gid = entry.mtime = 0
    entry.uname = entry.gname = ""
    return entry


if __name__ == "__main__":
    main()
