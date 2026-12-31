"""Fine-tune the re-ranker for filings on FinQA's 6,251 train questions.

The data says which page answers a question, but not which chunk of that page. So the loss only
asks that the right page's chunks *together* get most of the probability:

    loss = -log( sum of exp(score) over the right page's chunks / the same over all candidates )

The model is free to decide which of them matters. Wrong candidates are the chunks of other
pages that the search ranked highest, since those are the mistakes it has to correct.

Starts from the web-search model, not the one trained on products. Saves to
artifacts/filing-reranker. Takes about an hour on 4 CPU cores with bfloat16.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from filings_common import FINQA, MAX_PAIR_TOKENS, finqa_search
from train_reranker import learning_rate_factor
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hybridsearch.rag.filing_index import title_of
from hybridsearch.rag.t2ragbench import load_questions
from hybridsearch.reranker import BASE_MODEL, BASE_REVISION, encode_pairs

SEED = 0
QUESTIONS_PER_STEP = 8
RIGHT, WRONG = 3, 5  # chunks per question
LEARNING_RATE = 3e-5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/filing-reranker"))
    parser.add_argument("--bf16", action="store_true", help="for CPUs with AMX or AVX512-BF16")
    parser.add_argument("--limit", type=int, help="use only this many questions, to try it out")
    args = parser.parse_args()

    search = finqa_search()
    joined = search.index.joined
    chunks_of: dict[str, list[int]] = {}
    for row, (doc_id, _, _) in enumerate(joined.chunks):
        chunks_of.setdefault(doc_id, []).append(row)

    rng = np.random.default_rng(SEED)
    questions = load_questions(FINQA, "train")
    questions = [questions[i] for i in rng.permutation(len(questions))[: args.limit]]
    groups = []  # one per question: its text, right chunks, wrong chunks
    for question in questions:
        ranked = [hit.doc_id for hit in search.fuse(*search.candidates(question.text))]
        position = {row: i for i, row in enumerate(ranked)}
        right = sorted(
            chunks_of[question.doc_id], key=lambda row: position.get(row, len(joined.chunks))
        )
        wrong = [row for row in ranked if joined.chunks[row][0] != question.doc_id]
        # Two of the hardest, and the rest from further down the top 30.
        others = rng.permutation(np.arange(2, min(30, len(wrong))))[: WRONG - 2]
        groups.append((question.text, right[:RIGHT], wrong[:2] + [wrong[i] for i in others]))
    print(f"{len(groups):,} questions, {sum(len(r) + len(w) for _, r, w in groups):,} pairs")

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = -(-len(groups) // QUESTIONS_PER_STEP)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, steps)
    )

    def text(row: int) -> str:
        doc_id, _, chunk = joined.chunks[row]
        return f"{title_of(doc_id)}\n{chunk.text}"

    start, losses = time.perf_counter(), []
    for step in range(1, steps + 1):
        chosen = groups[(step - 1) * QUESTIONS_PER_STEP : step * QUESTIONS_PER_STEP]
        pairs = [(q, text(row)) for q, right, wrong in chosen for row in right + wrong]
        encoded = encode_pairs(tokenizer, *zip(*pairs, strict=True), max_tokens=MAX_PAIR_TOKENS)
        # Two halves by length, so that short texts are not padded to the longest one.
        order = np.argsort([len(e["input_ids"]) for e in encoded], kind="stable")
        parts = []
        for rows in np.array_split(order, 2):
            batch = tokenizer.pad([encoded[i] for i in rows], return_tensors="pt")
            with torch.autocast("cpu", torch.bfloat16, enabled=args.bf16):
                parts.append(model(**batch).logits[:, 0])
        scores = torch.cat(parts).float()[torch.from_numpy(np.argsort(order))]
        loss, first = 0.0, 0
        for _, right, wrong in chosen:
            own = scores[first : first + len(right) + len(wrong)]
            loss += torch.logsumexp(own, 0) - torch.logsumexp(own[: len(right)], 0)
            first += len(own)
        loss = loss / len(chosen)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if step % 50 == 0 or step == steps:
            minutes = (time.perf_counter() - start) / 60
            recent = float(np.mean(losses[-50:]))
            print(f"step {step}/{steps}  loss {recent:.4f}  {minutes:.1f} min", flush=True)

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    summary = {
        "questions": len(groups),
        "pairs": sum(len(r) + len(w) for _, r, w in groups),
        "steps": steps,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "first_loss": round(float(np.mean(losses[:50])), 4),
        "final_loss": round(float(np.mean(losses[-50:])), 4),
    }
    (args.out / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
