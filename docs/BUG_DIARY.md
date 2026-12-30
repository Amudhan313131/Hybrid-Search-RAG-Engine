# Bug diary

Each entry: symptom, cause, fix, lesson.

## 1. A test that could not fail (milestone 1)

**Symptom** the first draft of the worked-example test compared the second and third scores with themselves, so any wrong value would have passed.
**Cause** the expected numbers were left as placeholders before being worked out by hand.
**Fix** hard-coded the hand-calculated scores (0.4455, 0.3023, 0.2781). Caught on review, before the test was first run.
**Lesson** expected values must come from somewhere other than the code under test. That is also why BM25 is checked against `bm25s`.
