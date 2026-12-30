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
