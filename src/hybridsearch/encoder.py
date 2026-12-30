"""Turn text into vectors, so that texts with similar meaning point in similar directions.

Needs the optional `encoder` dependencies: `uv sync --extra encoder`.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from hybridsearch import esci
from hybridsearch.product_search import IndexConfig

_CHUNK = 20_000


@dataclass(frozen=True)
class EncoderConfig:
    """Chosen by benchmarks/choose_encoder.py. The revision pins the exact weights."""

    model: str = "BAAI/bge-small-en-v1.5"
    revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    pooling: str = "cls"  # "cls": the first token's vector. "mean": average of all tokens.
    # Some models are trained with fixed text in front of queries or passages.
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    passage_prefix: str = ""
    max_tokens: int = 64


class Encoder:
    def __init__(self, config: EncoderConfig, bf16: bool = False):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if bf16:
            dtype = torch.bfloat16
        source = {"pretrained_model_name_or_path": config.model, "revision": config.revision}
        self._tokenizer = AutoTokenizer.from_pretrained(**source)
        self._model = AutoModel.from_pretrained(**source, dtype=dtype).to(self.device).eval()
        self.dim = self._model.config.hidden_size

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.config.query_prefix + t for t in texts])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.config.passage_prefix + t for t in texts])

    def _encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """Return one unit-length float32 vector per text."""
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        if not texts:
            return out
        ids = self._tokenizer(texts, truncation=True, max_length=self.config.max_tokens)[
            "input_ids"
        ]
        # Texts in a batch are padded to the longest one, so group similar lengths.
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = self._tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt")
            batch = batch.to(self.device)
            with torch.inference_mode():
                tokens = self._model(**batch).last_hidden_state.float()
            if self.config.pooling == "cls":
                pooled = tokens[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (tokens * mask).sum(1) / mask.sum(1)
            # At unit length, the dot product equals the cosine similarity.
            out[rows] = torch.nn.functional.normalize(pooled).cpu().numpy()
        return out


def embed_queries(texts: Sequence[str], path: Path, encoder: Encoder) -> np.ndarray:
    """Encode queries once and keep them in `path`, so evaluation can rerun without a model.

    A file made from other texts or another model is replaced, not reused.
    """
    key = hashlib.sha256(json.dumps([asdict(encoder.config), list(texts)]).encode()).hexdigest()
    if path.exists():
        with np.load(path) as saved:
            if str(saved["key"]) == key:
                return saved["vectors"]
    vectors = encoder.encode_queries(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, vectors=vectors, key=key)
    return vectors


def embed_products(raw_dir: Path, out_dir: Path, encoder: Encoder, n_docs: int) -> None:
    """Write out_dir/products.npy, one row per product, in the same order as the BM25 index.

    Slow on a CPU, so progress is saved after every chunk and a rerun continues from there.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path, progress = out_dir / "products.npy", out_dir / "progress.json"
    settings = asdict(encoder.config) | {"fields": list(IndexConfig().fields), "n_docs": n_docs}
    done = 0
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved["settings"] != settings:
            raise RuntimeError(f"{out_dir} holds vectors made with other settings")
        done = saved["done"]
    vectors = np.lib.format.open_memmap(
        path, mode="r+" if done else "w+", dtype=np.float32, shape=(n_docs, encoder.dim)
    )
    products = esci.iter_products(raw_dir / esci.PRODUCTS, fields=IndexConfig().fields)
    texts = (p.text for p in islice(products, done, None))
    while chunk := list(islice(texts, _CHUNK)):
        vectors[done : done + len(chunk)] = encoder.encode_passages(chunk)
        vectors.flush()
        done += len(chunk)
        progress.write_text(json.dumps({"done": done, "settings": settings}, indent=2) + "\n")
        print(f"{done:,} / {n_docs:,} products", flush=True)
    if done != n_docs:
        raise RuntimeError(f"expected {n_docs} products, encoded {done}")
