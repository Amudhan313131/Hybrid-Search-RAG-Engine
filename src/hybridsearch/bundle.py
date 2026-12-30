"""Download the prebuilt indexes and models that the service needs.

Building them takes hours, and they are too large for git. They are attached to a GitHub
release instead. bundle.json, which is in git, lists every file with its checksum, so a given
version of the code always gets exactly the files it was measured with.

scripts/make_bundle.py makes the files and writes bundle.json.
"""

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa

RELEASES = "https://github.com/Amudhan313131/Hybrid-Search-RAG-Engine/releases/download"
MANIFEST = Path(__file__).with_name("bundle.json")
VECTORS = "vectors.npy"  # shipped as float16 to halve the download


def fetch(data_dir: Path, base_url: str | None = None) -> Path:
    """Download what is missing and return the folder. Safe to interrupt and run again."""
    manifest = json.loads(MANIFEST.read_text())
    folder = data_dir / manifest["version"]
    base_url = base_url or f"{RELEASES}/{manifest['version']}"
    for file in manifest["files"]:
        target = folder / file["path"]
        if target.exists():  # only ever put in place after its checksum passed
            continue
        print(f"{file['path']}: downloading {file['bytes'] / 1e6:,.0f} MB", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        packed = target.with_name(target.name + ".zst.partial")
        unpacked = target.with_name(target.name + ".partial")
        _download(f"{base_url}/{file['asset']}", packed, file["sha256"])
        with pa.input_stream(packed, compression="zstd") as src, unpacked.open("wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        packed.unlink()
        if file["path"] == VECTORS:
            _to_float32(unpacked)
        unpacked.rename(target)
    return folder


def _download(url: str, path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected:
        path.unlink()
        raise RuntimeError(f"{url}: checksum mismatch, expected {expected}")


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
