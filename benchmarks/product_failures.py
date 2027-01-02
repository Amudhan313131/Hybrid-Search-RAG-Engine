"""Where product search fails, on the 2,000 dev queries. Free: re-ranker scores are kept on disk.

Two questions. At which step is a good product lost, and which kinds of query do worst?
Only labelled results can be called wrong, so results without a label are counted apart.
Run tune_hybrid.py first. Writes benchmarks/results/product_failures.json, and with --show also
prints the worst queries of each kind, to be read by a person.
"""

import json
import re

import numpy as np
import pyarrow.parquet as pq
from filings_common import RESULTS
from hybrid_common import (
    BM25_INDEXES,
    arguments,
    fuse,
    load_split,
    product_texts,
    score_candidates,
    search_bm25,
    search_vectors,
)

from hybridsearch import esci
from hybridsearch.evaluation.metrics import mean_with_ci, ndcg
from hybridsearch.fusion import rerank_top
from hybridsearch.product_search import ProductSearch

NEGATION = re.compile(r"\b(without|not|no|non|except)\b", re.IGNORECASE)
RARE = 5  # a word in fewer products than this is misspelt, a model number or a rare name
METRIC = "nDCG@10, labelled results only"


def main() -> None:
    parser = arguments(__doc__)
    parser.add_argument("--show", type=int, default=0, help="how many queries to print per kind")
    args = parser.parse_args()
    tuning = json.loads((RESULTS / "hybrid_tuning.json").read_text())
    fusion, reranking = dict(tuning["best_fusion"]), tuning["best_reranking"]
    index = fusion.pop("index")

    queries, query_vectors = load_split(args, "dev")
    semantic = search_vectors(args, query_vectors)
    fused = fuse(search_bm25(index, queries), semantic, **fusion)
    shortlists = [{h.doc_id for h in hits[: reranking["depth"]]} for hits in fused]
    texts = product_texts(args.raw_dir, set().union(*shortlists))
    scores = score_candidates(args, "final", "dev", queries, shortlists, texts)
    rankings = {
        "BM25": [[h.doc_id for h in hits] for hits in search_bm25("short", queries)],
        "vectors": [[h.doc_id for h in hits] for hits in semantic],
        "full": [rerank_top(h, s, **reranking) for h, s in zip(fused, scores, strict=True)],
    }

    exact = [{d for d, label in q.labels.items() if label == "E"} for q in queries]
    has_exact = [i for i, e in enumerate(exact) if e]

    def lost_at(i: int) -> str:
        """The first step that left no product labelled Exact."""
        ranking, labels = rankings["full"][i], queries[i].labels
        if exact[i] & set(ranking[:10]):
            return "an Exact product is in the top 10"
        if not any(doc in labels for doc in ranking[:10]):
            return "nothing in the top 10 has a label, so nobody knows"
        if exact[i] & set(ranking[: reranking["depth"]]):
            return "re-ranker had one and put it below 10"
        if exact[i] & set(ranking[:1000]):
            return "found, but too low to be re-ranked"
        return "not in the top 1,000"

    steps = [lost_at(i) for i in has_exact]
    tenth = [
        queries[i].labels.get(doc, "no label")
        for i in range(len(queries))
        for doc in rankings["full"][i][:10]
    ]

    # The long index has every word of the title and the description.
    search = ProductSearch.load(*BM25_INDEXES["long"], mmap=True)
    rarest = [
        min((len(search.index.postings(t)[0]) for t in search.query_terms(q.text)), default=0)
        for q in queries
    ]
    words = [len(q.text.split()) for q in queries]
    kinds = {
        "all": np.ones(len(queries), bool),
        "1 or 2 words": np.array([w <= 2 for w in words]),
        "3 to 6 words": np.array([3 <= w <= 6 for w in words]),
        "7 words or more": np.array([w >= 7 for w in words]),
        "has a number": np.array([bool(re.search(r"\d", q.text)) for q in queries]),
        f"has a word in fewer than {RARE} products": np.array([r < RARE for r in rarest]),
        "says what it must not be": np.array([bool(NEGATION.search(q.text)) for q in queries]),
    }

    def condensed(name: str) -> np.ndarray:
        gains = [q.gains() for q in queries]
        return np.array(
            [
                ndcg([d for d in ranking if d in g], g, 10)
                for ranking, g in zip(rankings[name], gains, strict=True)
            ]
        )

    values = {name: condensed(name) for name in rankings}

    def ci(numbers) -> list[float]:
        return [round(v, 4) for v in mean_with_ci(numbers)]

    result = {
        "dev_queries": len(queries),
        "queries_with_an_exact_product": len(has_exact),
        "lost_at": {step: steps.count(step) for step in dict.fromkeys(sorted(steps))},
        "labels_in_top_10": {k: tenth.count(k) for k in ("E", "S", "C", "I", "no label")},
        METRIC: {
            kind: {"queries": int(chosen.sum())}
            | {name: ci(v[chosen]) for name, v in values.items()}
            | {
                "full minus BM25": ci((values["full"] - values["BM25"])[chosen]),
                "worse than BM25": int((values["full"] < values["BM25"])[chosen].sum()),
            }
            for kind, chosen in kinds.items()
        },
    }
    (RESULTS / "product_failures.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    if args.show:
        titles = pq.read_table(
            args.raw_dir / esci.PRODUCTS,
            columns=["product_title"],
            filters=[("product_locale", "=", "us")],
        )["product_title"]
        for kind, chosen in kinds.items():
            worst = [i for i in np.argsort(values["full"]) if chosen[i] and i in set(has_exact)]
            print(f"\n=== {kind}")
            for i in worst[: args.show]:
                print(
                    f"\n{queries[i].text!r}  {values['full'][i]:.2f}  BM25 {values['BM25'][i]:.2f}"
                )
                for doc in rankings["full"][i][:5]:
                    print(f"   {queries[i].labels.get(doc, '-')}  {titles[doc]}"[:130])
                best = next(iter(exact[i]))
                print(f"   wanted, e.g.  {titles[best]}"[:130])


if __name__ == "__main__":
    main()
