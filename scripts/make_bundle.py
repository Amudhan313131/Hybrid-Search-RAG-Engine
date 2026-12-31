"""Collect everything the service needs, compress it and write the checksums.

Needs `uv sync --extra encoder` and, already built: `hybridsearch download`, `embed` and
`build-hnsw`, benchmarks/tune_bm25.py and benchmarks/train_reranker.py. Files to upload go to
artifacts/release/<version>, and the list of them to src/hybridsearch/bundle.json.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from hybridsearch import esci
from hybridsearch.bundle import MANIFEST, VECTORS
from hybridsearch.catalogue import build_catalogue
from hybridsearch.encoder import EncoderConfig

# Smaller parts are easier to move around, and an interrupted download repeats less.
PART_BYTES = 400_000_000
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class QueryEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        tokens = self.model(**dict(zip(INPUTS, inputs, strict=True))).last_hidden_state
        return torch.nn.functional.normalize(tokens[:, 0])


class PairScorer(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return self.model(**dict(zip(INPUTS, inputs, strict=True))).logits[:, 0]


def export(module: torch.nn.Module, tokenizer, folder: Path, int8: bool) -> None:
    folder.mkdir(parents=True)
    tokenizer.save_pretrained(folder / "all")
    shutil.move(folder / "all/tokenizer.json", folder / "tokenizer.json")
    shutil.rmtree(folder / "all")
    example = torch.ones(2, 8, dtype=torch.long)
    path = folder / "model.onnx"
    torch.onnx.export(
        module.eval(),
        (example, example, torch.zeros_like(example)),
        str(path),
        input_names=list(INPUTS),
        output_names=["output"],
        dynamic_axes={name: {0: "batch", 1: "tokens"} for name in INPUTS}
        | {"output": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    if int8:
        full = path.rename(folder / "full.onnx")
        quantize_dynamic(full, path, weight_type=QuantType.QInt8, per_channel=True)
        full.unlink()


def split(asset: Path) -> list[dict]:
    """Cut a file into parts of at most PART_BYTES and return their names and checksums."""
    size = asset.stat().st_size
    paths = [asset]
    if size > PART_BYTES:
        count = -(-size // PART_BYTES)  # rounded up
        paths = [asset.with_name(f"{asset.name}.part{i}") for i in range(1, count + 1)]
        with asset.open("rb") as source:
            for path in paths:
                path.write_bytes(source.read(PART_BYTES))
        asset.unlink()
    parts = []
    for path in paths:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        parts.append({"asset": path.name, "bytes": path.stat().st_size, "sha256": digest})
    return parts


def compress_all(work: Path, release: Path, version: str, manifest: Path) -> None:
    """Compress every file of a folder for upload, and list them with their checksums."""
    files = []
    for path in sorted(p for p in work.rglob("*") if p.is_file()):
        name = path.relative_to(work).as_posix()
        asset = release / (name.replace("/", ".") + ".zst")
        with path.open("rb") as src, pa.CompressedOutputStream(str(asset), "zstd") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        parts = split(asset)
        size = sum(part["bytes"] for part in parts)
        files.append({"path": name, "parts": parts})
        print(f"{name}: {path.stat().st_size / 1e6:,.1f} MB, compressed {size / 1e6:,.1f} MB")
    manifest.write_text(json.dumps({"version": version, "files": files}, indent=2) + "\n")
    print(f"total: {sum(p['bytes'] for f in files for p in f['parts']) / 1e6:,.0f} MB in {release}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release tag, for example search-v1")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    work = args.artifacts / "bundle"
    release = args.artifacts / "release" / args.version
    for folder in (work, release):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)

    shutil.copytree(args.artifacts / "tuning/+description-stem", work / "bm25")
    shutil.copytree(args.artifacts / "hnsw", work / "hnsw")
    np.save(work / VECTORS, np.load(args.artifacts / "vectors/products.npy").astype(np.float16))
    build_catalogue(args.raw_dir / esci.PRODUCTS, work / "products.arrow")

    config = EncoderConfig()
    source = {"pretrained_model_name_or_path": config.model, "revision": config.revision}
    export(
        QueryEncoder(AutoModel.from_pretrained(**source, attn_implementation="eager")),
        AutoTokenizer.from_pretrained(**source),
        work / "encoder",
        int8=False,
    )
    trained = args.artifacts / "reranker/final"
    export(
        PairScorer(
            AutoModelForSequenceClassification.from_pretrained(trained, attn_implementation="eager")
        ),
        AutoTokenizer.from_pretrained(trained),
        work / "reranker",
        int8=True,
    )
    compress_all(work, release, args.version, MANIFEST)


if __name__ == "__main__":
    main()
