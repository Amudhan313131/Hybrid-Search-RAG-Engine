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
**Update** milestone 3 showed this is affordable for vectors too: encoding took about 40 minutes on a 4-core CPU and the HNSW build took 14.5 minutes. Every system is compared on the full catalogue.

## 7. Two evaluation protocols, never mixed

**Task 1 re-ranking:** order the labelled products of each query. This is the setting of published results. Because the full list is scored, a random ordering already gets 0.747 nDCG, so the random floor is always reported beside ours.
**Full-corpus retrieval:** search all products. Only about 20 products per query have labels, so good unlabelled results count as misses. Report the share of the top 10 that is labelled.

## 8. Index title, brand and color, stemmed, with k1 = 0.2 and b = 1.0

**Chose** by retrieval nDCG@10 on 2,000 train queries (`benchmarks/tune_bm25.py`). The test split was not read until the settings were fixed.
**Result** 0.253 to 0.288 on the 8,956 test queries, a gain of 0.035 (95% interval 0.031 to 0.039). The index also shrank from 786 MB to 147 MB.
**Why stemming** it helped for all four sets of fields, by 0.014 to 0.022. "shoes" now matches "shoe".
**Why such a low k1** a low k1 means repeating a word earns almost nothing. That suits titles, where a repeat is usually keyword stuffing. b = 1 then favours short, focused titles.
**Trade-off** adding bullets and descriptions finds more in the top 100 (dev recall@100 of 0.520 against 0.507) but ranks the top 10 worse (0.284 against 0.297). When a re-ranker reorders the top 100, the longer index may be the better candidate source. Tested again in decision 19.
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

## 13. Encoder: bge-small-en-v1.5, on title, brand and color

**Chose** from four small pretrained models by re-ranking the labelled products of 500 dev queries (`benchmarks/choose_encoder.py`).
**Result** it beat both MiniLM models by about 0.025 nDCG@10. Against e5-small-v2 the gap of 0.009 [-0.002, 0.020] is too small to call, so that was a coin toss between equals.
**Cost** it runs at half the speed of MiniLM. Products are encoded once, so quality mattered more.
**Not done** fine-tuning on ESCI. That would likely help and needs a GPU. Text is cut at 64 tokens, which covers more than 95% of products in the sample.

## 14. HNSW in Python compiled with Numba

**Instead of** plain Python, which would take far too long at 1.2M vectors, or Rust or C++.
**Why** the code still reads like the paper's pseudocode, and it reaches 85% of FAISS's query speed at 0.955 recall (1,028 against 1,203 queries per second, one thread each).
**Cost** the first call has to compile, and Numba's type errors are hard to read (bug diary 4).

## 15. HNSW settings: m = 16, ef_construction = 200, ef = 160

**Chose** common values for m and ef_construction, the same for FAISS so the comparison is fair. They are not tuned.
**ef = 160** is the smallest value tested that finds at least 95% of the true 10 nearest.
**Neighbour choice** follows the paper's algorithm 4 with a strict "closer than" test.
**Known limits**
- *Large groups of identical vectors.* With 30 copies of each vector, searches found 72% to 79% of them. FAISS found 79% to 82%. The tempting fix, "closer than or equal", made it worse (47% to 51%). With 5 copies all were found. In the catalogue only 4 product texts appear more than 32 times, so this was left alone.
- *Unreachable nodes.* 282 of 1,215,854 products (0.02%) cannot be reached by any path on layer 0, because later inserts removed the last link to them.
- *Memory.* The vectors take 1.9 GB as float32 and the links another 161 MB.

## 16. Measure HNSW separately from the encoder

**Chose** to report vector search twice, exact and through HNSW.
**Why** a poor result could come from the encoder or from the approximation, and the fixes are different. The gap turned out small: HNSW costs 0.002 nDCG@10 and 0.005 recall@100.

## 17. Keep both BM25 and vector search

**Why** neither wins outright. On the test split BM25 is better in the top 10, vector search finds more in the top 1000, and each finds about 10% of Exact products that the other misses in the top 100. Combining them is milestone 4.

## 18. Fuse by score, with BM25 at 0.6 and vectors at 0.4

**Chose** rescaling each system's scores to run from 0 to 1 and adding them with weights, on 2,000 dev queries (`benchmarks/tune_hybrid.py`).
**Instead of** reciprocal rank fusion, the usual default. The best of 84 rank-fusion settings scored 0.011 lower (95% interval 0.008 to 0.015).
**Why** ranks throw away how far apart the scores were. A product that BM25 scores far above the rest should count for more than a narrow first place.
**Trade-off** score fusion depends on the two systems' score ranges, so a new encoder means tuning the weight again. Rank fusion would be the safer choice with no labelled data to tune on.

## 19. Inside the hybrid, BM25 searches the longer index

**Chose** the index that also has bullets and descriptions (k1 = 0.4, b = 1.0) as the partner for vector search. This settles the question left open in decision 8.
**Why** alone it ranks worse than the short index (dev nDCG@10 of 0.281 against 0.296). Fused with vectors it ranks better, by 0.007 (0.001 to 0.012), and recall@100 is 0.575 against 0.562. The best system alone is not always the best partner.
**Cost** 745 MB on disk instead of 147 MB, for a small gain.
**In the ablation** the "BM25" row uses the short index, because that is BM25 at its best.

## 20. Blend the re-ranker's score with the fused score

**Chose** 0.6 re-ranker and 0.4 fusion.
**Instead of** sorting the shortlist by the re-ranker alone, which is what most tutorials do. That scored 0.019 lower on dev (0.015 to 0.023), and got worse the more candidates it was given: 0.337 at 20, 0.328 at 50, 0.318 at 100.
**Two possible reasons, and this data cannot separate them**
- The re-ranker trained only on products that somebody had labelled, so it may be fooled by the odd ones that retrieval brings back.
- It may be promoting good products that have no label, which count as wrong. At depth 50 the labelled share of its top 10 drops from 0.3364 to 0.2985, and nDCG over labelled results only is the same with or without blending (0.691).

Labelling a sample of the unlabelled results by hand would settle it.

## 21. Re-rank 50 products

**Rule** the smallest depth whose loss against the best depth is within noise.
**Result** 50. Going to 100 gains 0.0006 (-0.001 to 0.002) and doubles the slowest step.

## 22. Re-ranker: a 6-layer MiniLM cross-encoder, trained for one pass on ESCI

**Chose** `ms-marco-MiniLM-L6-v2`, which already knows web search, and trained it on 379,588 labelled pairs from 18,888 train queries. The 2,000 dev queries were left out. No test query shares an id or text with the training queries.
**Target** the model predicts the label's gain (1, 0.1, 0.01 or 0) with binary cross-entropy, because sorting by expected gain is what maximises nDCG.
**Unlabelled products were not used as wrong answers**, because many of them are good matches.
**Why this size** the 12-layer version scored 534 pairs per second on this CPU, against 920. Its quality was not tested.
**Not done** learning rate, loss and seed were not tuned, and one seed was trained. Quality was still rising at the end (dev Task 1 nDCG of 0.859, 0.861 and 0.864 after a quarter, a half and the full pass), so more training or a larger model may help. The confidence intervals cover the choice of queries, not luck in training.

## 23. Report nDCG over labelled results as well

**Why** most of the top 10 has no label and counts as wrong. A system can gain by returning products that happen to be labelled. Condensed nDCG removes the unlabelled results first, so a gain on both measures is much harder to explain away.

## 24. Run the models with ONNX Runtime in the service

**Instead of** PyTorch, which is still used to train and export them.
**Why** the Docker image is 1.0 GB on disk. The development environment with PyTorch is 6.3 GB. At full precision both models gave exactly the same scores in ONNX Runtime.
**Cost** an extra export step (`scripts/make_bundle.py`), and a check that the served files are as good as the ones evaluated (`benchmarks/served_quality.py`).

## 25. The served re-ranker uses 8-bit weights

**Chose** 8-bit integers for the re-ranker, full precision for the query encoder.
**Why** in one batch of 50 it took 136 ms against 290 ms at full precision. The encoder takes only 7 ms, so there was little to win there.
**Quality** nDCG@10 changed by -0.0008 (95% interval -0.0020 to 0.0004) on dev, which is what the choice was based on. The test split agrees: -0.0005 (-0.0011 to 0.0001).
**Side effects** on dev, only 11% of queries keep exactly the same top 10 in the same order. The changes are mostly swaps between products that score almost the same. A score also depends slightly on which products share its batch.
**Not tested** CPUs without VNNI instructions (older ones), where 8-bit models can lose more accuracy, and ARM.

## 26. Re-rank in batches of 3, on threads shared by all searches

**Instead of** one batch of 50 split across threads inside ONNX Runtime.
**Why** every text is padded to the longest in its batch, so sorting by length and using small batches wastes less work. They probably fit the CPU cache better too. That part is a guess.
**Result** with one search at a time, 147 ms became 70 ms. With four at once, 8.3 re-rankings per second became 17.7. Sizes 2 to 4 were about equal.
**Why shared threads** a lone search can use every core, and under load no core sits idle.

## 27. Prebuilt files come from a GitHub release, checksums from git

**Why** building everything takes hours. The files are too large for git, which would also keep every old version forever. A release is free and needs no new account.
**How** `bundle.json` lists every file with its SHA-256, and is part of the code. A given commit always runs with the files it was measured with, and a damaged download is refused.
**Size** 1.5 GB to download, 3.1 GB on disk. Vectors are sent as float16 to halve the largest file. Files over 400 MB are split, so an interrupted download repeats less.

## 28. Limit how many searches run at once, and refuse when the line is full

**Chose** one process that runs as many searches at once as there are cores, with up to 32 waiting. After that, new requests get a 503 straight away.
**Why** searching is CPU work, so running more at once only makes each one slower. With no limit on the line, an overloaded server makes everyone wait until they all time out.
**Why one process** Numba and ONNX Runtime release Python's global lock, so threads do run in parallel, and one process keeps one copy of everything in memory.
**Measured** capacity was 9.0 searches per second with 1 at a time, 13.3 with 2, 14.7 with 4 and 15.0 with 8.

## 29. Load tests send requests at a fixed rate

**Instead of** only using clients that wait for each answer before sending again. Those slow down whenever the server does, so they hide the waiting that real users would see. This mistake is known as coordinated omission.
**How** requests arrive at random moments at a set average rate, and latency counts from when each one was due.
**Limit** the load generator shares the machine's 4 cores with the server, so real capacity is probably a little higher.

## 30. Read PDFs with PDFium, and work out lines and tables in our own code

**Chose** `pypdfium2`, the PDF reader inside Chrome, only for characters and their positions. Rows, cells and tables are rebuilt in `rag/parse.py`.
**Instead of** PyMuPDF, whose AGPL licence requires a service built on it to publish its source, or to buy a licence, or a layout model, which is slow without a GPU. Neither was tested here.
**Why it matters** plain text extraction loses which year a number belongs to. A table row is kept as `Net income | $5,363 | $4,869`.
**Limits** no OCR, so scanned pages are empty. Column titles stacked over several lines come out one after another instead of above their column. Table structure was checked by eye on a few pages, because the dataset has no reference for it.

## 31. A chunk never crosses a page, and split tables repeat their column titles

**Why** every chunk has exactly one page, so a citation can always point to it, and evidence pages can be compared directly.
**Cost** a paragraph that runs over a page break is cut there. A table that continues on the next page keeps its titles only if the PDF repeats them.
**Sub-headings are not repeated**, only moved along with the rows below them. The first version repeated "Cash Flows from Operating Activities" above the investing rows, which is worse than no label (bug diary 9).
**Size** 128 tokens including the title. On FinQA's dev questions the fused search had an MRR of 0.838 at 128 tokens, 0.816 at 256 and 0.785 at 512. 64 tokens scored 0.841 but give twice as many chunks to store and search, so the largest size within 0.005 of the best was taken. On FinanceBench the size made no measurable difference to recall@5.

## 32. Search every chunk together with its document's name

**Why** a cash flow table rarely says "3M" or "10-K 2018", and the 84 filings have almost the same tables. The name comes from the file name, for example "3M 2018 10K".
**Measured in milestone 7.** On FinQA, MRR falls from 0.838 to 0.657 without the title. On FinanceBench there is no measurable difference, because the filter by company and year (decision 40) already does that job.

## 33. One index segment per filing, joined in memory

**Instead of** one large index that is edited in place, or rebuilt after each change.
**How** a segment is one file with a filing's chunks, vectors and inverted index. It is never modified. Add, update and delete create, replace or remove one file, and a crash leaves either the old file or the new one.
**Why the results equal a rebuild** BM25 needs totals over the whole collection, such as how many chunks contain a word. The first version added them up from the segments for each search. Since milestone 7, the segments are joined into one index in memory at the first search after a change. The files on disk stay separate.
**Difference from Lucene** Lucene also uses segments that never change. It only marks deleted documents, and they count in the totals until segments are merged. Here a segment is a whole filing, so deleting removes it completely.
**Why it changed** visiting every segment made BM25 take 22 ms at the median for 84 filings. Joined, it takes 7.2 ms with twice as many chunks.
**Cost** the first search after a change has to join everything again, and the whole index must fit in memory.
**One process** may write at a time. There is no lock to enforce that.

## 34. Compare filing vectors one by one, not with HNSW

**Why** exact search takes 2.2 ms at the median for the 99,379 chunks of 84 filings. HNSW takes 0.5 ms and finds 98.5% of the true top 10. Writing an answer with a language model will take far longer than either.
**What exact search gives** deleting is trivial and the results always equal a rebuild. An HNSW graph depends on the order of insertion, and deleting from it leaves holes in the paths that searches follow. The usual fix is to mark points as deleted and rebuild now and then.
**It also makes filters easy** (decision 40). An HNSW search that may only return 1 filing in 100 has to walk through many points it cannot use.
**When to change** the time grows with the number of chunks. With all 358 filings (432,289 chunks), BM25, encoding the question and vector search take 65 ms together. Part 1 has 1.2 million products and uses HNSW.

## 35. Encode each chunk on its own

**Instead of** in batches, as for the products.
**Why** padding changes a vector's last digits, so a chunk's vector would depend on its neighbours in the batch. Updates would then differ slightly from a rebuild. It also lets an update reuse the vectors of chunks whose text did not change.
**Cost** on 600 chunks, one by one ran at 44 chunks per second and batches at 105 (with bf16). 8-bit weights win that back (decision 38).

## 36. Search all 358 readable filings, not only the 84 with questions

**Why** a search over only the filings that have questions is easier than real use. Milestone 6 started with 84, and milestone 7 added the rest.
**Why 358 and not 368** the repository has 368 PDFs, but the dataset's list has 360. The other 8 include 5 copies under a different name, and finding a copy would wrongly count as a mistake. Two of the 360 are damaged in the repository itself.
**How much harder it is** recall@5 is 0.510 with 358 filings and 0.530 with 84, on the 50 test questions.
**Some copies remain** for example, a page of Amcor's 2023 report is also in its 2022 report. Finding it there counts as wrong, so the scores are slightly too low.
**Licence** the questions are CC BY-NC 4.0, non-commercial. They are downloaded at a fixed commit and not stored in this repository.

## 37. Tune on FinQA first

**Chose** the FinQA part of T²-RAGBench: 2,789 single pages of company reports with 8,280 usable questions. Its licence is CC BY 4.0. Its dev questions set the chunk size, BM25's k1 and b, and trained and tuned the re-ranker.
**Why** FinanceBench has 150 public questions. Tuning on them would have left nothing to test with.
**Weak point, known beforehand** its questions were rewritten by a language model that saw the page, so they share many words with it. Milestone 7 showed how much this matters (decision 41).
**Overlap** no page is in two splits, but 93 of the 224 dev reports also have test pages.

## 38. Encode filings with 8-bit weights

**Why** 101 chunks per second instead of 44. All 358 filings took 58 minutes on 4 cores.
**Cost** on FinQA dev, recall@5 and recall@10 did not change. MRR changed by -0.006 [-0.015, 0.004].
**Not in the command line yet** `hybridsearch index-filings` uses the published 32-bit encoder. The 8-bit one goes into the next release, with milestone 8.

## 39. Spell out fiscal periods

**What** "FY22" becomes "fiscal year 2022" and "Q2'2023" becomes "Q2 2023", in questions and in filings.
**Why** analysts write "FY2018" as one word and filings write "2018". Without this, the most important word of a question matched nothing (bug diary 11).

## 40. Only search the filings a question is about

**What** if the question names a company, only its filings are searched. If it names years, only filings for the latest of them, when the company has one. If it names neither, everything is searched.
**Why** a company repeats nearly the same sentences every year, and balance sheets of different companies look alike. The text of a passage cannot tell them apart. Search products do the same with metadata filters.
**Effect** on the 50 test questions, recall@5 is 0.340 without a filter, 0.380 with the company and 0.510 with company and year.
**Weak points** names are matched as written, so "JnJ" is not recognised and only the year is used. A wrong year hides the right filing completely: 2 of the 100 dev questions. Company and year come from the dataset's list, so your own PDFs would need such a list too.

## 41. Split FinanceBench after the first run failed

**What happened** the settings from FinQA were run once on FinanceBench and found 0.237 of the evidence pages in the top 5, against 0.989 on FinQA's test questions. That run is kept in `filing_retrieval_first_run.json`.
**What was done** the failures of 17 companies were read, and their 100 questions became dev questions. The other 15 companies' 50 questions became the test, and were scored again only after every setting was fixed and committed.
**Why by company** questions about the same filing are alike. A random split would leak.
**Weak point** the 50 were not untouched. They were in the first run, and totals over all 150 were seen. Nobody read their failures or chose a setting by them. 50 questions also give wide intervals.

## 42. No re-ranker for filings

**Why** on the 100 dev questions, neither re-ranker changed recall@5 measurably: 0.015 [-0.034, 0.068] for the web-search model and -0.010 [-0.043, 0.019] for the one trained on FinQA. They add 236 ms and 87 ms.
**The trap** on FinQA the trained one looked excellent, with a gain in MRR of 0.074 [0.055, 0.093]. It learned to match questions that share words with the page.
**On the test questions** the web-search model gained 0.060 [0.000, 0.133]. The choice was made on dev and stays. It is worth another look when milestone 8 has better questions to search with.

## 43. The model reads whole pages, the search still compares chunks

**Why** a chunk of 128 tokens is good for finding a page and too small for answering. Only 35 of the 189 evidence texts have 90% of their words in a single chunk, and a split table needs its other half.
**How many** the first 20 different pages. On the 100 dev questions, all evidence pages are among the first 5 pages for 41% of the questions, the first 10 for 55% and the first 20 for 68%. The cost grows with the number of pages, so 10 and 20 are both measured.
**Limit** whatever the search misses, the model cannot answer. It should then say so.

## 44. Citations are checked by code, not trusted

**What** the model has to copy the words it relies on. Code looks for those words on the page it named, in the same order and without a gap. A citation that fails is dropped, and an answer with no citation left is not shown.
**Why** a language model can invent a citation as easily as an answer. A second model could check it, but would make mistakes of its own and cost more.
**What is ignored** case, spaces and punctuation, because table cells are separated in different ways. Digits have to match exactly. On FinanceBench's dev questions, 1,431 of 1,451 evidence lines of at least four words were found on their page by this check. The other 20 lost a character in the dataset, such as "revenuesproduct".
**What it does not show** that the quote supports the answer. A real quote about the wrong year passes. That is measured separately, as faithfulness.

## 45. Two separate grades: correct and faithful

**Correct** compares the answer with the reference, without showing the sources. **Faithful** compares every statement with the cited pages, without showing the reference.
**Why** they fail differently. An answer can be right by luck or from the model's memory, and an answer can follow a page perfectly that is about the wrong year. One grade would hide which of the two happened.
**The judge is a language model**, so its labels are compared with a person's for 50 answers. The person does not see the judge's verdict first.

## 46. Questions that the filings cannot answer

**Why** FinanceBench only has questions with an answer. A system that always answers would look perfect there.
**What** 30 questions written for this project: 10 about companies that are not in the collection, 10 about years it does not cover, and 10 about things companies do not publish. Half are for development and half for the test.
**Weak point** they were written by the project itself, not by independent people, and 30 is few.

## 47. Every reply is stored, and spending has a limit

**Why** running a benchmark again should be free and give the same result. A language model can answer the same question differently each time, so without stored replies a comparison of two settings would include that noise.
**The limit** counts everything ever paid for in the folder, not only the current run, and stops before the next request.

## 48. The filing index is its own release

**What** `filings-v1` has the index of 358 filings, the 8-bit encoder, and each filing's company and year: 417 MB. `search-v1` stays as it is.
**Why** the products did not change, and a new release of everything would be another 1.5 GB to upload and download. The service only fetches the filings if it has a key for the language model.
**Half precision** the published vectors have 16 bits per number instead of 32, which halves them. The order of a few pages changes: 127 of the 150 questions keep exactly the same first 20 pages. Recall@5, @10 and @20 are the same on dev and on test. Milestone 8 is measured with the published files.

## 49. Claude Haiku 5.5 answers, Claude Sonnet 5.6 judges

**Why Haiku** the budget is about US$10 for everything. One pass over the 115 development questions with 20 pages each is estimated at $0.39 with Haiku 5.5, $7.77 with Sonnet 5.6 and $15.54 with Opus 5.6. Several settings have to be compared, so only the first fits.
**Why a different judge** a model tends to be kind to its own answers. Grading reads far less text than answering, so a stronger model is affordable there.
**Weak point** both are from the same company and may share blind spots. That is one reason to compare the judge with hand labels (decision 45).
**Where it runs** on the author's computer, so the key never leaves it. The key is in a `.env` file, which git ignores, and has a spending limit.
**Changing it** `rag/llm.py` is all that the rest of the code knows about a model. Another provider needs one class with one method.

## 50. Compare two settings question by question

**Why** both settings answer the same 100 questions, so `benchmarks/compare_answers.py` takes the difference per question and then its interval, redrawing whole documents. Two separate intervals can overlap although one setting is reliably better, because each also contains how much the questions differ in difficulty.
**Also reported** how many questions only one of the two got right, and the score where both had all the evidence. A loss there means that more pages distracted the model.

## 51. Rewritten searches can be switched on, and are not the default yet

**What** `answers.py --rewrite` lets the model write one to three searches in the words a filing uses, and merges their results by rank. The company and year still come from the question.
**Not the default** because finding more pages is only half of it. Whether the answers improve has to be measured with the same questions first.

## 52. Two rules added to the prompt after reading the wrong dev answers

**What was read** all 50 wrong answers of the four dev runs, 25 different questions. No wrong answer clearly used a page of the wrong company or year when the question named one.
**Rule 1** do not answer a narrower question. With only a fourth quarter, or only one segment, the model answered about that instead of abstaining.
**Rule 2** give a clear yes or no when asked for a judgement. The model found the right quick ratio of 0.54, then said the sources give no benchmark for "healthy". That followed from the rule to use only the sources, so common yardsticks are now allowed.
**Not done** the dataset calculates a quick ratio as current assets without inventories, divided by current liabilities. The model uses cash, securities and receivables, which is as common. Telling it which formula to use would raise the score without making the system better.
**Weak point** both rules come from dev questions, so their effect on dev is optimistic. Only the test questions can show it.

## 53. A wrong answer costs two points, a correct one earns one

**Why** choosing by correct answers alone rewards guessing. Rewritten searches with 20 pages had the most correct answers on dev, 79, and also the most wrong ones, 17.
**What it means** answering is only worth it if it is right more than two times out of three.
**Fixed before the next run** plain and rewritten searches, both with 20 pages and the new prompt, are compared on dev by this score. Rewriting is chosen only if its score is higher. Then the test questions are asked once.

## 54. A person labels the test answers, not the dev answers

**Why** the wrong dev answers were read together with the judge's reasons, so labels for them would no longer be independent. The labels also check the judge on the same answers that the reported number comes from.
**Limit** the labels are made after the test run and change no setting.

## 55. The question is searched as written, with 20 pages

**Result** with the new prompt, plain search has 77 correct and 10 wrong dev answers, a score of 0.57. Rewritten searches have 80 correct and 12 wrong, a score of 0.56. By the rule fixed in decision 53, plain search is used.
**How close it is** one point in 100 questions is chance. With equal scores, plain search is still the better choice, because it needs one request less and about a second less.
**Kept** rewriting stays in the code as an option of the benchmark. It finds more pages, 0.87 against 0.68 of the questions have all their evidence, so a model that uses them better could change the result.

## 56. The hand labels are used as first given

**What** the author labelled the 39 answers of the test run in one pass, without seeing the judge's verdicts. Two labels do not fit the text (see the findings). They stay, and count against the agreement.
**Why not correct them** the slips were found by comparing with the judge. Correcting only those would raise the agreement by construction. A second person labelling everything would be the proper way.
**What it means** the reported accuracy is the judge's, and the share by hand labels is given next to it.

## 57. Nothing is changed because of the test result

**Why** the test questions were asked once, after decision 55. Six questions were refused although their pages were given, and some of that looks fixable with another rule in the prompt. Adding the rule and asking again would turn the test questions into tuning questions.
**Instead** the causes are listed in the findings as known limits.

## 58. A failure is only counted where a label says so

**What** the product failure analysis separates queries that are known to fail (152 of 2,000) from queries where nothing in the top 10 has a label (364).
**Why** "platform shoes" scores 0.00 although its first results are platform shoes. Counting unlabelled results as failures would send the work to the wrong place.
**Read by hand** only the eight worst queries of each kind. They show what can go wrong, not how often.
