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
**Open** k1 and b are defaults, not tuned. Tuning comes in milestone 2, on a dev split of train.

## 4. Score every matching document

**Chose** term-at-a-time scoring over full posting lists.
**Instead of** WAND or Block-Max WAND, which skip documents that cannot reach the top k.
**Why** it is simple and exact. On 500 random train queries it took 8.3 ms at p50 and 55.2 ms at p99 (one process, Intel Xeon at 2.10 GHz, scoring and top-10 only, no server).
**Weakness** the slow queries are those with very common words ("and" is in 968k products). Stop-word removal is the cheap fix, WAND is the strong one. Decide after milestone 2 shows the effect on quality.

## 5. Simple tokenizer: no stemming, no stop words

**Chose** lowercase, strip HTML and apostrophes, split on punctuation, keep decimals whole.
**Why** a plain baseline makes later gains measurable.
**Known harm** "women" does not match "womens", and "without ethernet" matches products with Ethernet.

## 6. Index all 1,215,854 US products

**Instead of** only the 482,105 that have Task 1 labels.
**Why** searching only labelled products is an easier problem than real search.
**Open** building HNSW in Python over 1.2M vectors may be too slow. If so, every system in the ablation must use the same smaller corpus, and the README must say so.

## 7. Two evaluation protocols, never mixed

**Task 1 re-ranking:** order the labelled products of each query. This is the only number comparable to published results. The dataset's README reports 0.83 nDCG, which uses the full list, not the top 10. Because the full list is scored, even a random ordering scores high (one later paper reportedly gives 0.7483; milestone 2 will measure our own). Always report the random floor beside our result.
**Full-corpus retrieval:** search all products. Only about 20 products per query have labels, so good unlabelled results count as misses. Report the share of the top 10 that is labelled.
