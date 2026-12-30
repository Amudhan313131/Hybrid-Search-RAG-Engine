# Decision log

Each entry: what was chosen, what else was possible, why, and what would change it.

## 1. Flat arrays for posting lists

**Chose** two arrays holding all postings end to end, plus an offsets array.
**Instead of** a dict of Python lists, or compressed postings.
**Why** a posting costs 6 bytes (int32 doc id, uint16 count), and numpy can score a whole list at once. Measured: 124.5M postings, 786 MB on disk including vocabulary and ids.
**Cost** the index cannot be changed in place. Part 2 needs incremental updates, so milestone 6 will need a design for that, probably small segments that get merged, as Lucene does.
**Revisit if** memory becomes the limit: storing gaps between doc ids with variable-byte coding would shrink it.

## 2. Build by collecting triples, then sorting

**Chose** writing (term, doc, count) triples in document order, then one stable sort by term.
**Why** stable sorting keeps each posting list ordered by doc id with no extra work.
**Cost** everything must fit in memory: peak 5.4 GB for the 1.2M products. A larger corpus would need sorted blocks on disk merged at the end.

## 3. Lucene's BM25 variant, k1 = 1.2, b = 0.75

**Chose** idf = ln(1 + (N - df + 0.5) / (df + 0.5)), without the constant (k1 + 1) factor.
**Why** the original idf goes negative when a term is in more than half the documents. "and", "for" and "the" all are here. The constant factor cannot change the ranking.
**Update** k1, b and the text fields were tuned in milestone 2: see decision 8.

## 4. Score every matching document

**Chose** term-at-a-time scoring over full posting lists.
**Instead of** WAND or Block-Max WAND, which skip documents that cannot reach the top k.
**Why** it is simple and exact. On 500 random train queries it took 8.3 ms at p50 and 55.2 ms at p99 (one process, Intel Xeon at 2.10 GHz, scoring and top-10 only, no server).
**Weakness** the slow queries are those with very common words ("and" is in 968k products). Stop-word removal is the cheap fix, WAND is the strong one.
**Update** milestone 2 took the cheap fix and a smaller index: p99 is now 13.1 ms. See decisions 8 and 9.

## 5. Simple tokenizer: no stemming, no stop words (replaced by 8 and 9)

**Chose** lowercase, strip HTML and apostrophes, split on punctuation, keep decimals whole.
**Why** a plain baseline makes later gains measurable.
**Known harm** "women" does not match "womens", and "without ethernet" matches products with Ethernet.

## 6. Index all 1,215,854 US products

**Instead of** only the 482,105 that have Task 1 labels.
**Why** searching only labelled products is an easier problem than real search.
**Open** building HNSW in Python over 1.2M vectors may be too slow. If so, every system in the ablation must use the same smaller corpus, and the README must say so.

## 7. Two evaluation protocols, never mixed

**Task 1 re-ranking:** order the labelled products of each query. This is the setting of published results. Because the full list is scored, a random ordering already gets 0.747 nDCG, so the random floor is always reported beside ours.
**Full-corpus retrieval:** search all products. Only about 20 products per query have labels, so good unlabelled results count as misses. Report the share of the top 10 that is labelled.

## 8. Index title, brand and color, stemmed, with k1 = 0.2 and b = 1.0

**Chose** by retrieval nDCG@10 on 2,000 train queries (`benchmarks/tune_bm25.py`). The test split was not read until the settings were fixed.
**Result** 0.253 to 0.288 on the 8,956 test queries, a gain of 0.035 (95% interval 0.031 to 0.039). The index also shrank from 786 MB to 147 MB.
**Why stemming** it helped for all four sets of fields, by 0.014 to 0.022. "shoes" now matches "shoe".
**Why such a low k1** a low k1 means repeating a word earns almost nothing. That suits titles, where a repeat is usually keyword stuffing. b = 1 then favours short, focused titles.
**Trade-off** adding bullets and descriptions finds more in the top 100 (dev recall@100 of 0.520 against 0.507) but ranks the top 10 worse (0.284 against 0.297). When a re-ranker reorders the top 100, the longer index may be the better candidate source. Test this again in milestone 4.
**Not tried** weighting each field separately (BM25F).

## 9. Drop stop words from queries

**Chose** removing Lucene's 33 stop words from queries, unless nothing else is left ("the who").
**Why** no measurable quality change (-0.0005, 95% interval -0.0025 to 0.0014) and p99 falls from 20.8 to 13.1 ms on 500 dev queries.
**Note** the index keeps them, so this can be undone without a rebuild. "Not" and "no" are dropped too. BM25 could not use them to exclude products anyway. The encoder and re-ranker will see the full query.

## 10. The published ESCI score swaps two labels

Amazon's evaluation script maps Substitute to level 2 and Complement to level 3, then gives level 2 a gain of 0.01 and level 3 a gain of 0.1. Their training code uses the opposite, 0.1 for Substitute and 0.01 for Complement.
**Chose** the correct gains for all our results, plus one row with the swapped gains for comparing with the published 0.83.
**Still not a like-for-like comparison** the 0.83 covers English, Spanish and Japanese queries. Ours covers English only.

## 11. Break ties at random when re-ranking

**Why** catalogue order hints at relevance. On its own it scores 0.007 nDCG above random over the 20,888 train queries (95% interval 0.0055 to 0.0084). Breaking ties by catalogue position would have credited BM25 with that. Retrieval is not affected: reversing tie order moved nDCG@10 by 0.001 on 600 queries.

## 12. Dev queries are held out for good

The 2,000 dev queries are a fixed, seeded sample of train. The re-ranker in milestone 4 must not train on them.
