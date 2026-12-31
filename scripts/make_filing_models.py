"""Make the 8-bit models for searching filings, in artifacts/filing-models.

    encoder        the service's query encoder, now also used for passages
    reranker-base  the web-search re-ranker, as published
    reranker       the same after benchmarks/train_filing_reranker.py, if that has been run

8-bit weights encode passages about twice as fast (decision 38). Needs
`uv sync --extra encoder` and `hybridsearch fetch`.
"""

import shutil
from pathlib import Path

from make_bundle import PairScorer, export
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hybridsearch.bundle import fetch
from hybridsearch.cli import SERVICE_DIR
from hybridsearch.reranker import BASE_MODEL, BASE_REVISION

OUT = Path("artifacts/filing-models")
TRAINED = Path("artifacts/filing-reranker")


def main() -> None:
    source, encoder = fetch(SERVICE_DIR, only="encoder/") / "encoder", OUT / "encoder"
    if not encoder.exists():
        encoder.mkdir(parents=True)
        shutil.copy(source / "tokenizer.json", encoder)
        quantize_dynamic(
            source / "model.onnx",
            encoder / "model.onnx",
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    rerankers = {"reranker-base": (BASE_MODEL, BASE_REVISION), "reranker": (TRAINED, None)}
    for name, (model, revision) in rerankers.items():
        if model == TRAINED and not TRAINED.exists():
            continue
        shutil.rmtree(OUT / name, ignore_errors=True)
        source = {"pretrained_model_name_or_path": model, "revision": revision}
        scorer = AutoModelForSequenceClassification.from_pretrained(
            **source, attn_implementation="eager"
        )
        export(PairScorer(scorer), AutoTokenizer.from_pretrained(**source), OUT / name, int8=True)
        print(OUT / name)


if __name__ == "__main__":
    main()
