# Findings log

What was tried, what was measured and what it showed, including results that went the wrong way.
Choices and their reasons are in the [decision log](DECISIONS.md), mistakes in the
[bug diary](BUG_DIARY.md).

"Dev" is 2,000 train queries held out for tuning. "Test" is the 8,956 test queries. Brackets are
95% confidence intervals. All timings are from one Intel Xeon at 2.10 GHz with 4 cores.

## Milestone 1: data and BM25 index (30 Dec 2026)

| Finding | Evidence |
|---|---|
| The download matches the published dataset. | English Task 1: 29,844 queries and 601,354 labels, the same as the dataset's table. |
| The US catalogue has 1,215,854 products, of which 482,105 have a Task 1 label. | Counted from the files. |
| Our BM25 scores are right. | They match a brute-force scorer and the `bm25s` library in tests, and 12 real results recomputed from raw text. |
| Common words dominate the cost. | "and" is in 967,848 products. Query p50 was 8.3 ms, p99 was 55.2 ms. |
| Over half of the vocabulary is noise. | 465,575 of 856,854 terms appear in one product only. |
| BM25 ignores meaning. | "hdmi cable without ethernet" returned cables with Ethernet. "red running shoes women" ranked fuzzy slippers second. |

## Milestone 2: evaluation and BM25 tuning (30 Dec 2026)

| Finding | Evidence |
|---|---|
| Our metrics are right. | They match `trec_eval` on 200 random queries in tests, and to within 1e-15 on 600 real ones. |
| Amazon's published 0.83 nDCG was scored with two labels swapped. | Their evaluation script gives Substitute 0.01 and Complement 0.1. Their training code does the opposite. |
| Random ordering already scores 0.747 nDCG on Task 1. | Exact expected value over the test queries. |
| Catalogue order hints at relevance. | It scores 0.007 [0.0055, 0.0084] above random on the 20,888 train queries. Reverse order scores 0.021 below. |
| Stemming helps for every choice of text fields. | Dev nDCG@10 rises by 0.014 to 0.022. |
| Longer text finds more but ranks worse. | With descriptions, dev recall@100 is 0.520 against 0.507, but nDCG@10 is 0.284 against 0.297. |
| Titles want a very low k1. | Best is k1 = 0.2, b = 1.0. Textbook k1 = 1.2, b = 0.75 scores 0.277 on dev, the tuned values 0.297. |
| Dropping stop words from queries changes speed, not quality. | nDCG@10 changes by -0.0005 [-0.0025, 0.0014]. p99 falls from 20.8 to 13.1 ms. |
| Tuning holds up on unseen queries. | Test nDCG@10 rises from 0.253 to 0.288, a gain of 0.035 [0.031, 0.039]. |
| Most results have no label. | Only 29% of the tuned top 10 is labelled, so absolute scores understate quality. |

## Milestone 3: vectors and HNSW (30 Dec 2026)

| Finding | Evidence |
|---|---|
| Encoding the whole catalogue on a CPU is practical. | About 40 minutes in total with bfloat16 and batches of 256, partly while other jobs ran. A sample ran at 627 products per second, against 165 at full precision with batches of 64. |
| bfloat16 hardly changes the vectors. | Lowest cosine similarity to full precision was 0.99988 on 4,000 products. |
| bge-small and e5-small are too close to separate. | Gap of 0.009 [-0.002, 0.020] in re-ranking nDCG@10 on 500 dev queries. Both beat MiniLM. |
| Our HNSW is as accurate as FAISS's. | Recall@10 is within 0.01 at every ef from 10 to 640. At ef = 160: 0.955 against 0.956. |
| It is slightly slower than FAISS to search. | 1,028 against 1,203 queries per second at ef = 160. |
| It built faster than FAISS here. | 868 s against 1,308 s, one thread each. One run each, so treat it as rough. |
| HNSW is about 190 times faster than exact search at 0.955 recall. | 1,028 against 5.5 queries per second. It computes 2,292 distances per query, not 1.2 million. |
| **Vector search alone ranks worse than BM25.** | Test nDCG@10 is 0.263 against 0.288, a gap of -0.025 [-0.030, -0.021]. |
| Part of that gap may be missing labels. | Only 26% of its top 10 is labelled, against 29% for BM25. When both order the same labelled products, vector search wins: 0.840 against 0.829, a gap of 0.011 [0.009, 0.014]. |
| Vector search finds more when it looks deeper. | Test recall@1000 is 0.741 against 0.709. At 100 the two are level. |
| The two find different products. | Of the Exact products, 40% are in both top 100s, 10% only in BM25's and 10% only in vector search's. |
| Groups of 30 or more identical vectors break HNSW, ours and FAISS's. | See decision 15. |

## Milestone 4: fusion and re-ranking (30 Dec 2026)

| Finding | Evidence |
|---|---|
| **Every component earns its place.** | Test nDCG@10: BM25 0.288, vectors 0.260, fused 0.322, fused + re-ranker 0.349. Removing any one part costs at least 0.027, with every interval clear of zero. |
| Fusion beats both of its parts. | It gains 0.034 [0.031, 0.038] over BM25 alone, and recall@100 rises by 0.076 [0.072, 0.081]. |
| The gains are not just luck with labels. | Over labelled results only, the full system beats BM25 by 0.073 [0.069, 0.077]. |
| Fusing by score beats fusing by rank. | By 0.011 [0.008, 0.015] on dev, best setting against best setting. |
| The best BM25 index alone is not the best partner. | The longer index loses alone (0.281 against 0.296) and wins when fused (0.328 against 0.321). Dev. |
| **The re-ranker alone should not decide the order.** | On dev at depth 100 it scores 0.318, below the 0.328 of no re-ranking at all. Blended with the fused score it reaches 0.357. See decision 20. |
| Training on ESCI helps. | The full system scores 0.017 [0.015, 0.019] more on test than with the same model before training. |
| Ordering labelled products (Task 1) is now 0.861 nDCG on test. | BM25 scores 0.829, vectors 0.840, the untrained re-ranker 0.838. With the published gains it is 0.843 [0.839, 0.846]. |
| Two thirds of the final top 10 still has no label. | 33.3% is labelled, against 29.2% for BM25. |
| Re-ranking is most of the waiting time. | 75 ms of the 110 ms median with bf16, 230 of 273 ms with fp32. One query at a time, 500 dev queries. |
| Timings vary between runs. | fp32 re-ranking had a median of 189 ms in one run and 230 ms in another. |
| Garbage collection doubled p99 latency. | 337 ms with it, 167 ms after `gc.freeze()`. See bug diary 6. |
| "hdmi cable without ethernet" is better, not solved. | The first fused result has Ethernet. The top three after re-ranking do not mention it. That is one query, not a measurement. |

**Unfair to two rows** depth and blending were tuned for the full system, then reused for "BM25 +
re-ranker" and "vectors + re-ranker". Tuning those separately might narrow the gap a little.

## Milestone 5: service (30 Dec 2026)

Load tests ran against the Docker container on the same 4-core machine, 500 requests each.

| Finding | Evidence |
|---|---|
| The served system is as good as the one evaluated. | Test nDCG@10 is 0.3484 against 0.3489, a gap of -0.0005 [-0.0011, 0.0001]. |
| It answers in about 110 ms until it nears its limit. | p50 is 105 to 113 ms and p99 203 to 245 ms at 2 to 8 requests per second. At 12, they are 137 and 433 ms. |
| It can answer about 15 searches per second. | 15.5 and 17.3 in two runs. |
| Re-ranking is what limits it. | Without it, 74 per second and a p50 of 43 ms at 30 requests per second. |
| **Small batches doubled re-ranking speed.** | 17.7 against 8.3 re-rankings per second. See decision 26. |
| 8-bit weights with small batches beat bf16 in PyTorch, with no special hardware needed. | 70 ms for 50 products, against 75 ms. The two were timed in different runs. |
| Giving one search all the threads was the wrong design. | One batch of 50 on 4 threads: 4.8 searches per second. Four searches on one thread each: 7.3. |
| When overloaded it refuses quickly. | At 40 requests per second it refused 302 of 600 with a 503. The ones it answered had a p50 of 2.0 s and a p99 of 2.6 s, and none failed. |
| Memory use is modest. | 1.3 GB for the container. The indexes are read from disk, and the operating system caches up to 3.1 GB of them. |
| HNSW was not thread-safe. | See bug diary 7. |
| A fresh clone runs with one command. | `docker compose up` downloaded all 21 files from the GitHub release, checked them and was ready in 43 s on a fast data-centre connection. The image was already built. |

## Milestone 6: reading and indexing filings (31 Dec 2026)

84 filings, 12,013 pages, 48,074 chunks of up to 256 tokens. From `benchmarks/filings_coverage.py`
and `benchmarks/filings_updates.py`.

| Finding | Evidence |
|---|---|
| **Every evidence page can be traced to chunks.** | All 168 pages that FinanceBench cites have chunks. For all 168, the cited page is also the best match in its filing for the dataset's own copy of the text, so page numbers line up. |
| Almost nothing is lost. | 166 of 168 pages have every letter and digit of the dataset's copy. The other two miss a few letters, such as "ff" in "differentiated", that PDFium does not return. |
| No number is known to be missing. | 165 pages match exactly. In the other three the dataset's copy has lost its spaces, for example "31,2015" for "31, 2015". |
| **Changing filings one by one equals a full rebuild.** | 4 filings deleted and added back, 4 replaced by half and then restored. All 150 questions gave the same top 100 with exactly the same scores, for BM25 and for vectors. |
| It also holds halfway. | With 4 filings gone and 4 cut in half, BM25 equals one large index built by Part 1's code on all 150 questions. |
| Changes are cheap. | Deleting takes under 1 ms and adding a filing 12 to 25 s, nearly all of it encoding. The full build took 21 minutes. |
| Updates reuse what did not change. | Cutting a filing in half took 1 to 3 s, because no chunk had to be encoded again. |
| Searching one segment per filing is slower than one index would need to be. | BM25 has a p50 of 22 ms and a p99 of 52 ms. |
| **Evidence is often spread over several chunks.** | Only 64 of the 189 evidence texts have at least 90% of their words in one chunk. The median is 59%. Many are whole financial statements. This matters for chunk size in milestone 7. |
| Some pages cannot be read. | 65 pages gave no text. 40 are scanned exhibits, such as a benefits plan in Walmart's report, 2 only have a logo and 23 are blank. None is an evidence page. |

**Not measured** whether numbers are in the right column. Tables on five evidence pages were compared
with the printed page by eye. Every row matched, except that AMD's stacked column titles came out as
separate lines.

## Milestone 7: finding the right page (31 Dec 2026)

358 filings, 432,289 chunks of up to 128 tokens. The score is the share of evidence pages found in the
top 5 (recall@5). Brackets are 95% intervals that resample whole documents, because questions about
the same filing are not independent. From `benchmarks/filing_retrieval.py`.

| Finding | Evidence |
|---|---|
| **Headline: 0.510 [0.381, 0.655] recall@5** | 50 questions about 15 companies that nothing was tuned on. Recall@10 is 0.670 [0.535, 0.812]. |
| **The first run failed.** | Settings from FinQA gave 0.237 [0.160, 0.323] on all 150 questions, but 0.989 [0.981, 0.995] on FinQA's own test questions. |
| The fixes carry over to companies they were not made for. | On the same 50 questions, 0.270 [0.155, 0.386] more than the first run's best system. |
| **Finding the filing mattered most.** | Test recall@5: 0.340 searching everything, 0.380 with the right company, 0.510 with company and year. |
| Fusion does not beat vectors alone at 5 pages. | Test: vectors 0.550, fused 0.510, difference 0.040 [-0.047, 0.135]. BM25 alone is clearly worse, at 0.270. On FinQA it is the other way round: BM25 0.949, vectors 0.923. |
| Re-ranking has no measurable benefit on dev. | See decision 42. Training on FinQA helped a lot on FinQA and not here. |
| Chunk size hardly matters on FinanceBench. | 84 filings, test: 0.530 at 128 and at 256 tokens, 0.460 at 512 (difference -0.070 [-0.167, 0.016]). |
| The title hardly matters once filings are filtered. | 84 filings, test: 0.530 with and without. On FinQA, without a filter, MRR drops from 0.838 to 0.657. |
| **What is left is finding the page.** | Of 59 dev questions with a page missing, 45 have the right filing in the top 5 but no right page. In 5 the filing is not in the top 5, in 2 it was filtered out, and 7 found some of their pages. |
| Questions rarely name the table they need. | Of 8 failures with the right filing but the wrong page that were read by hand, 6 needed the income statement, for questions such as "does Boeing have an improving gross margin". |

**Idea for milestone 8** let a language model rewrite the question before searching ("gross margin"
to "consolidated statements of operations, revenue, cost of sales"). The language model could also be
given whole pages instead of chunks, because chunks of 128 tokens rarely hold a full table: only 35
of 189 evidence texts have 90% of their words in one chunk.

**Rechecked** with the changed index: every evidence page still has chunks, and changing filings one
by one still equals a full rebuild on all 150 questions, for BM25 and for vectors.

## Milestone 8: answers on the dev questions (first prompt, 31 Dec 2026)

100 answerable questions, answered by Claude Haiku 5.5 and graded by Claude Sonnet 5.6. The settings
were compared on these questions, so none of this is a headline number. The judge is not yet checked.

| Setting | Correct | Wrong | No answer | All evidence pages given |
|---|---|---|---|---|
| Question as written, 10 pages | 68 | 8 | 24 | 52 |
| Question as written, 20 pages | 77 | 11 | 12 | 68 |
| Rewritten searches, 10 pages | 75 | 14 | 11 | 75 |
| Rewritten searches, 20 pages | 79 | 17 | 4 | 87 |

| Finding | Evidence |
|---|---|
| **More pages give more correct answers.** | 20 against 10 pages: 0.09 [0.024, 0.159] more correct, 0.03 [-0.011, 0.070] more wrong. |
| **Rewriting finds more pages, but the answers are not measurably better.** | At 20 pages: 0.02 [-0.036, 0.072] more correct, 0.06 [0.000, 0.125] more wrong. |
| **It rescues harder questions, and does not measurably confuse the model.** | On the 67 questions with all evidence in both runs, 60 were right with and without rewriting, and 5 against 6 were wrong. On the 20 that only rewriting gave the evidence for, wrong answers went from 2 to 7, right ones from 9 to 13, and unanswered ones from 9 to 0. |
| Accuracy given the evidence is misleading here. | It falls from 0.96 (question as written, 10 pages) to 0.84 (rewritten, 20 pages) mostly because harder questions join: of the 36 new ones, 26 are right. The first 52 go from 50 right to 48. |
| **Some "wrong" answers agree with the filing.** | Checked on the page for five questions. One reference says Pfizer is spinning off Upjohn in 2023, which the filing says was completed in November 2020. |
| The citation check catches single digits. | One quote had an operating profit of 11,164. The page says 11,162, and the quote was rejected. |
| All 15 questions without an answer were refused, in every run. | 5 each on companies, periods and things that are not disclosed. |

**With the second prompt** (decision 52), 20 pages. The score is correct answers minus two times the
wrong ones, per question (decision 53).

| Setting | Correct | Wrong | No answer | Score | Score with the first prompt |
|---|---|---|---|---|---|
| **Question as written (chosen)** | 77 | 10 | 13 | 0.57 | 0.55 |
| Rewritten searches | 80 | 12 | 8 | 0.56 | 0.45 |

The two rules helped rewriting most: 5 fewer wrong answers and 1 more correct one. Both prompts were
judged on the questions the rules came from, so this is optimistic. All 15 questions without an answer
were refused again.

## Milestone 8: the test questions, asked once (2 Jan 2027)

50 questions about companies that were never used for tuning. Searched as written, 20 pages, second prompt.
Intervals resample whole documents.

| Measure | Result |
|---|---|
| **Correct, of all questions** | **0.64 [0.471, 0.848]**: 32 correct, 7 wrong, 11 not answered |
| Correct, of the 39 answered | 0.821 [0.692, 0.941] |
| All evidence pages among the 20 given | 0.78 [0.646, 0.923] |
| Every statement supported by the cited pages | 0.949 [0.872, 1.000] of answers |
| Cites a page that the dataset lists as evidence | 0.821 [0.684, 0.944] of answers |
| Quotes found word for word on the cited page | 89 of 89 |
| Questions without an answer that were refused | 15 of 15 |
| Cost per question | $0.0032 |
| Time of the language model | p50 3.0 s, p95 7.2 s |

**The score is lower than on dev** (0.64 against 0.77), and by the rule of decision 53 it is 0.36
against 0.57. The interval is wide, so part of this can be chance. More questions were refused, 0.22 against
0.13. On dev, 1 of the 68 questions with all evidence was refused. On test, 6 of 39 were.

**The 11 questions that were not answered**

| Cause | Questions |
|---|---|
| Evidence not among the 20 pages | 5. Three of them ask whether a margin is a useful measure for a bank or a card company. |
| The question's year is not the company's | 3, all about Ulta Beauty. The question says FY2023 for the year that ended in January 2023, which the company calls fiscal 2022. For one of them the model had worked out the right share, 36.5%, and then refused it as the wrong year. |
| The right answer is "none" | 3. The model saw a form that lists no debt securities, or no spending on acquisitions, and said that the sources have no answer. |

**The 7 wrong answers**

| Cause | Questions |
|---|---|
| The reference does not match the filing | 1. PayPal's balance sheet has current assets of 57,517 and current liabilities of 45,101, so 12.4 billion as answered. The reference says 1.6 billion. |
| Another reading of the question | 3. JPMorgan's value per share is 82.31 by book value and 66.56 by tangible book value, and the filing prints both. Its "Corporate segment" is listed apart from its four "business segments". AES's inventory turnover is 12 with average inventory and 9.5 with the year-end figure; the answer led with 12 and also gave 9.5. |
| The question names no company | 1. The answer picked Amcor and said so. The reference is about Ulta Beauty. |
| Incomplete, and evidence was missing | 2 |

All seven count as wrong in the score.

**The judge against a person.** The author labelled the same 39 answers in one pass.

| Measure | Result |
|---|---|
| Same verdict | 33 of 39, 0.846 |
| Cohen's kappa | 0.41 |
| Judge said correct, person said wrong | 2 |
| Judge said wrong, person said correct | 4 |
| Correct by the judge, by the person | 32 and 34 of 39 |

Agreement looks high because most answers are correct. Kappa removes what chance would give, and 0.41 is
only moderate. Two of the six differences look like slips of the person: an answer with the same figure as the
reference was labelled wrong, and an answer about another company was labelled correct. They were not changed
(decision 56). The judge is the stricter of the two, so it does not seem to flatter the system. With 39
labels from one person, more than that cannot be said.

**Faithful is not the same as correct.** All 7 wrong answers were fully supported by the pages they cite. Two
correct answers were marked unfaithful: one gave 1.43% where 1,248 / 87,583 is 1.42%, and one
explained what value at risk means, which the page does not.

## Milestone 9: failures and a clean start (2 Jan 2027)

The causes and examples are in [where it fails](FAILURES.md).

| Finding | Evidence |
|---|---|
| **The right product is rarely lost in the search itself.** | Of 2,000 dev queries, 21 have no Exact product in the top 1,000 and 58 have one too low to be re-ranked. In 73 the re-ranker had one and put it below 10. |
| For 364 queries nobody can tell. | Nothing in their top 10 has a label. |
| Unusual words are the hardest. | With a word found in fewer than 5 products: 0.573 nDCG@10 over labelled results, against 0.691 for all queries. |
| The full system is not better on every query. | It is ahead of BM25 for every kind of query, but behind it on 586 of 2,000 single ones. |
| A clean clone runs with one command, both halves. | `docker compose up` built the image in 40 s, downloaded both releases and was ready after 79 s in total on a fast data-centre connection. `/search` and `/ask` both replied. Python's base image was already there, and a stand-in replaced the language model. |
| **An update did not reach the service.** | After a `git pull`, `docker compose up` kept using the old image, so `/ask` was missing. The README now says to add `--build`. |
