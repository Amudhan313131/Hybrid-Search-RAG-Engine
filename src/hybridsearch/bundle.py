"""Download the prebuilt indexes and models that the service needs.

Building them takes hours, and they are too large for git. They are attached to a GitHub
release instead. bundle.json, which is in git, lists every file with its checksum, so a given
version of the code always gets exactly the files it was measured with. filings.json does the same
for the filings, which are a release of their own.

scripts/make_bundle.py and scripts/make_filings_bundle.py make the files and write the lists.
"""

import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa

RELEASES = "https://github.com/Amudhan313131/Hybrid-Search-RAG-Engine/releases/download"
MANIFEST = Path(__file__).with_name("bundle.json")
FILINGS_MANIFEST = Path(__file__).with_name("filings.json")
VECTORS = "vectors.npy"  # shipped as float16 to halve the download


def fetch(
    data_dir: Path, base_url: str | None = None, only: str = "", manifest_file: Path | None = None
) -> Path:
    """Download what is missing and return the folder. Safe to interrupt and run again.

    `only` limits it to paths that start with this, such as "encoder/". A .tar file becomes a
    folder of that name.
    """
    manifest = json.loads((manifest_file or MANIFEST).read_text())
    folder = data_dir / manifest["version"]
    base_url = base_url or f"{RELEASES}/{manifest['version']}"
    for file in manifest["files"]:
        target = folder / file["path"].removesuffix(".tar")
        if not file["path"].startswith(only):
            continue
        if target.exists():  # only ever put in place after its checksum passed
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        packed = target.with_name(target.name + ".joined.partial")
        unpacked = target.with_name(target.name + ".partial")
        with packed.open("wb") as joined:
            for part in file["parts"]:
                downloaded = _download(base_url, part, target.parent)
                with downloaded.open("rb") as source:
                    shutil.copyfileobj(source, joined, length=1 << 20)
        for part in file["parts"]:
            (target.parent / part["asset"]).unlink()
        with pa.input_stream(packed, compression="zstd") as src, unpacked.open("wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        packed.unlink()
        if file["path"] == VECTORS:
            _to_float32(unpacked)
        if file["path"].endswith(".tar"):
            _extract(unpacked)
        unpacked.rename(target)
    return folder


def _extract(path: Path) -> None:
    """Replace a tar file by a folder with its contents."""
    inside = path.with_name(path.name + ".inside")
    shutil.rmtree(inside, ignore_errors=True)  # from an interrupted fetch
    with tarfile.open(path) as tar:
        tar.extractall(inside, filter="data")
    path.unlink()
    inside.rename(path)


def _download(base_url: str, part: dict, folder: Path) -> Path:
    path = folder / part["asset"]
    if path.exists():  # left by an interrupted fetch, after its checksum passed
        return path
    print(f"{part['asset']}: downloading {part['bytes'] / 1e6:,.0f} MB", flush=True)
    partial = path.with_name(path.name + ".partial")
    digest = hashlib.sha256()
    url = f"{base_url}/{part['asset']}"
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != part["sha256"]:
        partial.unlink()
        raise RuntimeError(f"{url}: checksum mismatch, expected {part['sha256']}")
    partial.rename(path)
    return path


def _to_float32(path: Path) -> None:
    """Rewrite in place, a block at a time so that memory use stays low."""
    source = np.load(path, mmap_mode="r")
    wide = path.with_name(path.name + ".f32")
    out = np.lib.format.open_memmap(wide, mode="w+", dtype=np.float32, shape=source.shape)
    for start in range(0, len(source), 100_000):
        out[start : start + 100_000] = source[start : start + 100_000]
    out.flush()
    del source, out
    wide.replace(path)
