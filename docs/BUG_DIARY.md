# Bug diary

Each entry: symptom, cause, fix, lesson.

## 1. A test that could not fail (milestone 1)

**Symptom** the first draft of the worked-example test compared the second and third scores with themselves, so any wrong value would have passed.
**Cause** the expected numbers were left as placeholders before being worked out by hand.
**Fix** hard-coded the hand-calculated scores (0.4455, 0.3023, 0.2781). Caught on review, before the test was first run.
**Lesson** expected values must come from somewhere other than the code under test. That is also why BM25 is checked against `bm25s`.

## 2. Tie-breaking leaked label information (milestone 2)

**Symptom** ordering products by catalogue position, with no search at all, scored 0.752 nDCG on the dev queries. Random scored 0.744.
**Cause** catalogue order in the dataset is related to the labels, and the re-ranking evaluation broke ties by catalogue position.
**Fix** ties are now broken by a shuffle seeded with the query id.
**Lesson** test the evaluation with a ranking that should score no better than random. If it does, the evaluation is leaking.

## 3. Tuning stopped at the edge of the grid (milestone 2)

**Symptom** the first search chose k1 = 0.2, the lowest value offered. It had also chosen the text fields first, at k1 = 1.2.
**Cause** the grid was centred on textbook values, and settings that affect each other were tuned one at a time.
**Fix** added k1 = 0.05 and 0.1, and searched fields, k1 and b together. The same settings won, now with worse values on both sides of k1.
**Lesson** a winner on the edge of a grid means the grid is too small.

## 4. HNSW crashed on any index over 50,000 vectors (milestone 3)

**Symptom** all tests passed, then the first build on the real catalogue failed with a Numba type error.
**Cause** vectors are inserted in batches of 50,000. The first batch returned the entry point as a 64-bit integer, and the second needed it as 32-bit. The tests used 5,000 vectors, so no test ever reached a second batch.
**Fix** convert it back to 32-bit. A new test shrinks the batch to 700, so it crosses several batch boundaries, and checks that the graph is identical.
**Lesson** when code works in chunks, test with more than one chunk.

## 5. Longer lists got a better score (milestone 4)

**Symptom** while tuning fusion, nDCG over labelled results jumped from 0.596 to 0.675 when each system gave 1,000 results instead of 100. nDCG@10 hardly moved.
**Cause** that metric drops unlabelled results and scores the first 10 left, so a longer list has more chances to fill its 10 places. Two fused lists of 1,000 hold up to 2,000 results, which gave fusion an unfair lead over either system alone.
**Fix** every ranking is cut to 1,000 results before scoring. The 0.675 became 0.664. Settings were chosen by nDCG@10, which was not affected.
**Lesson** compare systems at the same depth, and check what a new metric does when list lengths differ.

## 6. One query in 65 took an extra quarter of a second (milestone 4)

**Symptom** p99 for a whole search was 358 ms, but the p99s of its steps added up to only 227 ms.
**Cause** the slowest queries each had one step about 245 ms too long, and it was not always the same step. Python's garbage collector was scanning everything loaded at startup, about 476,000 objects. Logging its runs showed 8 full scans in 520 queries, each 233 to 282 ms.
**Fix** `gc.freeze()` after loading tells the collector to skip those objects. No scan over 20 ms was left, and p99 fell from 337 to 167 ms in a before-and-after run. The median did not change.
**Lesson** look at the slowest requests one by one. The API in milestone 5 needs the same call at startup.

## 7. Vector search gave wrong answers when used in parallel (milestone 5)

**Symptom** found while reading the code before building the API, then reproduced: with 4 threads, 1,330 of 2,000 queries returned different results from the same queries run one at a time. Nothing crashed.
**Cause** to avoid clearing a large array for every search, HNSW keeps one array of visited nodes and marks it with a search number. All searches shared it. The compiled code releases Python's global lock, so searches truly overlapped and skipped nodes that another search had marked.
**Fix** each thread has its own array. A new test runs searches on 4 threads and compares them with one at a time.
**Lesson** Python's global lock does not protect compiled code. The docstring already said "not safe to call from several threads", but a comment does not stop anyone.

## 8. The download overwrote itself (milestone 5)

**Symptom** after large files were split into parts, all tests passed but a real fetch stopped with "file not found" at `products.arrow`.
**Cause** a part being downloaded and the joined file were both named `products.arrow.zst.partial`. It only happened for files that are in the top folder and not split. In the tests, every file came in two parts.
**Fix** the joined file has its own name, and the tests now include an unsplit file in the top folder.
**Lesson** test data should cover each shape the real data has. Running the real thing once found what the tests did not.

## 9. Capital spending was labelled as operating cash flow (milestone 6)

**Symptom** found by reading the chunks of 3M's cash flow statement. The table is split into parts, and the part with "Purchases of property, plant and equipment" had "Cash Flows from Operating Activities" above it. That row belongs to investing activities.
**Cause** every part repeats the lines above the first row of numbers. The first sub-heading is one of those lines, but it only describes the rows directly below it.
**Fix** sub-headings are now part of the table's body. When a cut falls right after one, it moves to the next part.
**Lesson** no count of missing words could have shown this, because nothing was missing. Read the output.

## 10. Two extraction problems that only showed on real pages (milestone 6)

**Symptom** the first version turned "following" into "fofollowing" and "Industrial" into "Indudustrial" in 3M's report. Other filings looked fine.
**Cause** PDFium was asked for the text inside rectangles. In some PDFs every letter is placed separately, so the rectangles overlap and letters are read twice.
**Fix** read characters one by one, each exactly once, and join them into words at the spaces.
**Lesson** check more than one file. PDFs from different companies are built very differently.

## 11. "FY2018" matched nothing (milestone 7)

**Symptom** BM25 found 0.95 of the right pages in the top 5 on FinQA and 0.11 on FinanceBench. For "FY2018 capital expenditure for 3M", its first result was a report by MGM Resorts from 2015.
**Cause** the tokenizer keeps "FY2018" as one word. Filings write "2018", so the year was ignored, and the rest of the question ("relying on the details shown in the cash flow statement") fits any company. FinQA's questions write years as filings do, so tuning there could not show it.
**Fix** spell out fiscal years and quarters, and search only the company and year in the question (decisions 39 and 40).
**Lesson** a high score on data that is easier than real use says little. Look at real questions before tuning.

## 12. An empty question stopped the benchmark (milestone 7)

**Symptom** the FinQA test run crashed after eight minutes, while adding up the results.
**Cause** one of the 1,147 test questions is an empty string in the dataset. BM25 found nothing, and the code asked for the first result.
**Fix** that question is left out, and a search without results now counts as wrong instead of crashing.
**Lesson** check a new dataset for empty fields before a long run.

## 13. A failed request counted as a correct refusal (milestone 8)

**Symptom** the first real run reported 15 of 15 questions refused correctly among those the filings cannot answer. In the same run, the output listed several of those questions as failed with HTTP 429, too many requests.
**Cause** a failed request was turned into an answer without text, and the score counted every answer without text as a refusal. The benchmark sent eight long prompts at once and went over the account's limit of 500,000 input tokens per minute.
**Fix** a failure is no longer an answer. If any request fails, nothing is graded or written (`evaluation/batch.py`). The benchmark also waits as long as the server asks, up to 50 times, so running out of the limit slows it down instead of failing.
**Also found** the time of a reply included failed attempts and the waiting between them. Now only the request that succeeded is timed. Times stored before this fix are too long by an unknown amount and must not be reported.
**Lesson** "no answer" and "no reply" have to be different things in the code. The person running it noticed because the score was perfect while errors were on the screen.
