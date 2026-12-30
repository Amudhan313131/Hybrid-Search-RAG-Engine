"""Fine-tune the re-ranker on ESCI's labelled train pairs, leaving out the 2,000 dev queries.

Each pair's target is its gain (Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0), with
binary cross-entropy as the loss. The model therefore learns to predict the expected gain, and
sorting by expected gain is the order that maximises DCG.

Products without a label are never used as negatives: nobody checked them, and some are good.

Saves to artifacts/reranker/final, with earlier checkpoints beside it to show whether more
training would help. One pass takes about an hour on 4 CPU cores with bfloat16.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hybridsearch import esci
from hybridsearch.evaluation.product_queries import GAINS, dev_queries, load_queries
from hybridsearch.product_search import IndexConfig
from hybridsearch.reranker import BASE_MODEL, BASE_REVISION, encode_pairs

SEED = 0
BATCH = 64
LEARNING_RATE = 3e-5
WARMUP = 0.05  # share of steps spent raising the learning rate from zero
CHECKPOINTS = (0.25, 0.5)


def batches(lengths: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffle, then group similar lengths inside blocks of 50 batches to cut padding."""
    order = rng.permutation(len(lengths))
    result = []
    for start in range(0, len(order), BATCH * 50):
        block = order[start : start + BATCH * 50]
        block = block[np.argsort(lengths[block], kind="stable")]
        result += [block[i : i + BATCH] for i in range(0, len(block), BATCH)]
    return [result[i] for i in rng.permutation(len(result))]


def learning_rate_factor(step: int, steps: int) -> float:
    warmup = WARMUP * steps
    return step / warmup if step < warmup else (steps - step) / (steps - warmup)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/bm25"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/reranker"))
    parser.add_argument("--bf16", action="store_true", help="for CPUs with AMX or AVX512-BF16")
    args = parser.parse_args()

    external_ids = json.loads((args.index_dir / "external_ids.json").read_text())
    train = load_queries(args.raw_dir, "train", external_ids)
    held_out = {q.query_id for q in dev_queries(train)}
    train = [q for q in train if q.query_id not in held_out]
    needed = {doc for q in train for doc in q.labels}
    products = esci.iter_products(args.raw_dir / esci.PRODUCTS, fields=IndexConfig().fields)
    texts = {doc: p.text for doc, p in enumerate(products) if doc in needed}
    pairs = [(q.text, texts[doc], GAINS[label]) for q in train for doc, label in q.labels.items()]
    print(f"{len(train):,} queries, {len(pairs):,} pairs", flush=True)

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model.to(device).train()

    encoded = encode_pairs(tokenizer, [q for q, _, _ in pairs], [p for _, p, _ in pairs])
    targets = torch.tensor([gain for _, _, gain in pairs])
    lengths = np.array([len(e["input_ids"]) for e in encoded])
    plan = batches(lengths, np.random.default_rng(SEED))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, len(plan))
    )
    save_at = {round(share * len(plan)): f"checkpoint-{share}" for share in CHECKPOINTS}
    start, losses = time.perf_counter(), []
    for step, rows in enumerate(plan, 1):
        batch = tokenizer.pad([encoded[i] for i in rows], return_tensors="pt").to(device)
        with torch.autocast(device, torch.bfloat16, enabled=args.bf16 or device == "cuda"):
            logits = model(**batch).logits[:, 0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.float(), targets[rows].to(device)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if step % 200 == 0 or step == len(plan):
            minutes = (time.perf_counter() - start) / 60
            recent = float(np.mean(losses[-200:]))
            print(f"step {step}/{len(plan)}  loss {recent:.4f}  {minutes:.1f} min", flush=True)
        if step in save_at:
            model.save_pretrained(args.out / save_at[step])
            tokenizer.save_pretrained(args.out / save_at[step])

    model.save_pretrained(args.out / "final")
    tokenizer.save_pretrained(args.out / "final")
    summary = {
        "queries": len(train),
        "pairs": len(pairs),
        "steps": len(plan),
        "batch": BATCH,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "final_loss": round(float(np.mean(losses[-200:])), 4),
    }
    (args.out / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
