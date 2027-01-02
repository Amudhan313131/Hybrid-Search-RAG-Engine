# How it was built, step by step

This is the whole project in plain words: every step, and what each one revealed. You do not need to know
anything about search engines.

## What it does

It is a search engine with two jobs.

1. **Find products.** You type "red running shoes". It picks the best matches out of 1.2 million products.
2. **Answer questions about companies.** You ask "What did 3M spend on equipment in 2018?". It finds the right
   page in 358 company reports, answers, and shows you the exact words it used. If the reports do not say, it
   tells you that.

## The whole story in one table

| Step | What was built | The most useful thing it revealed |
|---|---|---|
| 1 | Search by words | It finds words, not meaning |
| 2 | A way to measure quality | A random order already scores 0.747 out of 1 on one of the tests |
| 3 | Search by meaning | On its own it is *worse* than searching by words |
| 4 | Both together, plus a second look | The two searches together beat either one alone |
| 5 | A service anyone can start | Small batches made the slowest part twice as fast |
| 6 | Reading company reports | A PDF has no tables, only letters at positions |
| 7 | Finding the right page | 99% on an easy test was 24% on a real one |
| 8 | Answers with proof | A perfect score was hiding a bug |
| 9 | Finding out where it fails | Many apparent failures are products that nobody ever graded |

## Six ideas you need

| Word | What it means |
|---|---|
| **Query** | What you type into the search box. |
| **Label** | A person's grade for one product and one query: exact match, substitute, goes with it, or irrelevant. |
| **nDCG** | A score from 0 to 1. Good results near the top earn more than good results further down. |
| **Dev questions** | The practice paper. You may look at it as often as you like while you improve things. |
| **Test questions** | The real exam. You take it once, at the end. |
| **Range in brackets** | 0.64 [0.47, 0.85] means: we measured 0.64, and the true value is probably between 0.47 and 0.85. |

---

## Step 1: Search by words

**Goal:** type words, get the products that contain them.

**1.1 Get the data.** Amazon published 1,215,854 products, and 601,354 grades that people gave for 29,844
queries.
*Revealed:* the counts matched the published ones, so nothing was lost on the way.

**1.2 Build the index.** Reading 1.2 million products for every search would take far too long. So the work is
done beforehand, like the index at the back of a book: for each word, a list of the products that contain it.
*Revealed:* more than half of all the words appear in only one product. They are typos, codes and rare names.

**1.3 Give each match a score.** The formula is called BM25. It has three simple ideas:
- A rare word counts more than a common one.
- Saying a word twice helps a little, not twice as much.
- A match in a short text counts more than one in a long text.

*Example.* You search "red shoes":

| Product | Score | Why |
|---|---|---|
| red running shoes | 0.4455 | has both words |
| red red dress | 0.3023 | has one word, twice |
| blue running shoes shoes | 0.2781 | has one word twice, but is longer |

**1.4 Check that it is right.** The scores were compared with a slow, simple version and with another library.
They agreed.
*Revealed:* the first test compared a number with itself, so it could never fail. A test needs an answer that
comes from somewhere else.

**What step 1 taught:** it is fast, and it understands nothing. "HDMI cable *without* ethernet" returned cables
with Ethernet.

---

## Step 2: Measure quality

**Goal:** replace "looks good" with a number.

**2.1 Build the scoring.** It was checked against the standard tool, and both gave the same numbers.

**2.2 Score a random order.** This is the floor that everything has to beat.
*Revealed:* when you only sort products that already have a grade, a random order scores 0.747. So 0.8 on that
test is much less impressive than it sounds.

**2.3 Score an order that should be no better than random.** For this, the products were left in
the order they have in the file.
*Revealed:* it scored better than random. The order of the file gave away a little of the answer. Ties are now
broken at random, so the system gets no credit for that.

**2.4 Compare with the published score.**
*Revealed:* Amazon's own scoring script has two of the grades swapped. To compare fairly, the results are shown
both ways.

**2.5 Tune it on the practice queries.** Which text should be searched? How much should a repeated word count?
*Revealed:*
- Treating "shoes" and "shoe" as the same word always helped.
- Searching only the title, brand and color gave a better top 10 than searching the long descriptions too.
- Skipping words like "the" did not change the quality, but made the slowest searches faster, 13.1 ms instead
  of 20.8.

**Result on the test queries: from 0.253 to 0.288.**

**What step 2 taught:** only 29% of the results it shows have a grade. The rest count as wrong, even if they are
good. So these scores are for comparing systems, not for saying "28.8% good".

---

## Step 3: Search by meaning

**Goal:** find a "couch" when somebody types "sofa".

**3.1 Turn text into numbers.** A small language model turns each product into 384 numbers. Products that mean
similar things get similar numbers. This took about 40 minutes for all products, on a normal processor.

**3.2 Find the closest ones quickly.** Comparing a query with all 1.2 million products manages 5.5 searches per
second. The fix is called HNSW. Think of finding a house by asking people on the street: each one points you to
somebody who lives closer. You get there after a few questions, without knocking on every door.
*Revealed:* it crashed on the real data although every test passed. It adds products in groups of 50,000, and the
tests had only 5,000, so they never reached a second group.

**3.3 Compare it with FAISS**, the library most people use.

| | Searches per second | True top 10 found |
|---|---|---|
| Checking everything | 5.5 | 100% |
| This project | 1,028 | 95.5% |
| FAISS | 1,203 | 95.6% |

**3.4 Compare meaning with words.**
*Revealed:* **meaning alone was worse, 0.260 against 0.288.** But the two find different things. Each one finds
about 10% of the good products that the other misses.

**What step 3 taught:** newer is not automatically better. Do not replace the old search. Combine them.

---

## Step 4: Combine them, then take a second look

**Goal:** get the best of both.

**4.1 Add the two scores together.** Each list is first stretched to run from 0 to 1, so they can be added fairly.
*Revealed:* **0.322, better than either one alone.** Adding scores also beat the usual method, which only looks
at the positions in each list. The positions forget whether first place was a clear win or a narrow one.

**4.2 Train a second judge.** The first search is fast and rough, like sorting job applications. Then a slower
model reads the best 50 carefully together with the query, like an interview. It learned from 379,588 graded
examples.

**4.3 Let the second judge decide alone.**
*Revealed:* **it made things worse**, 0.318 against 0.328 on the practice queries. Mixing its opinion with the
first score fixed that: 0.357.

**4.4 Remove one part at a time**, to see whether each is needed.

| System | Score on the test queries |
|---|---|
| Words only | 0.288 |
| Meaning only | 0.260 |
| Words + meaning | 0.322 |
| **Words + meaning + second judge** | **0.349** |

![Score of each combination](../benchmarks/results/ablation.svg)

**4.5 Find out why some searches were slow.**
*Revealed:* one search in 65 took an extra quarter of a second. Python was tidying up its memory in the middle
of searches. One line of code stopped that, and the slowest searches went from 337 ms to 167 ms.

**What step 4 taught:** every part earns its place, but only when mixed in the right way.

---

## Step 5: Make it a service

**Goal:** anybody can start it with one command.

**5.1 Make the models smaller.** The second judge now uses less exact numbers, 8 bits instead of 32.
*Revealed:* more than twice as fast, and the quality stayed the same as far as can be measured.

**5.2 Change how the work is split.** Instead of 50 products at once, it reads them in groups of 3.
*Revealed:* **twice as much work per second**, 17.7 against 8.3. Short texts no longer wait for long ones.

**5.3 Let several people search at once.**
*Revealed:* 1,330 of 2,000 searches gave different results when they ran at the same time. Nothing crashed. The
searches were sharing one notepad and writing over each other's notes. Now each has its own.

**5.4 Decide what happens when it is too busy.** It says "too busy" straight away instead of letting everyone wait.

**5.5 Put the finished indexes online**, so nobody has to spend hours building them. Each file is checked after
the download.
*Revealed:* the first real download overwrote its own file. The tests had not covered that kind of file.

**5.6 Put it under pressure.** It answers in about 110 ms, and can handle about 15 searches per second on 4
processor cores.

**What step 5 taught:** running the real thing once finds problems that the tests miss.

---

## Step 6: Read the company reports

**Goal:** turn PDFs into text that can be searched, without mixing up the numbers.

**6.1 Get the text out.** A PDF does not contain tables. It contains letters, and the position of each one on the
page. Rows and columns have to be worked out from those positions.
*Revealed:* in some reports, "following" came out as "fofollowing". Those PDFs are built differently, and letters
were read twice.

**6.2 Cut it into pieces.** Each piece is about a paragraph long and belongs to exactly one page, so it can always
be quoted. When a table is cut, the column titles are repeated on top.
*Revealed:* money spent on equipment was listed under the wrong heading, "operating activities". No automatic
check noticed. It was found by reading the output.

**6.3 Add, change and remove reports** without starting again.
*Revealed:* after reports were removed, changed and put back, all 150 questions gave exactly the same results as a
fresh start. Adding a report takes 12 to 25 seconds. Rebuilding everything took 21 minutes, for the 84 reports
used in this step.

**What step 6 taught:** read your own output. Counting words cannot tell you that a number has the wrong label.

---

## Step 7: Find the right page

**Goal:** for a question, put the page with the answer in the top 5.

**7.1 Tune it on a large set of practice questions.**
*Revealed:* it found 98.9% of the pages. That looked finished.

**7.2 Try a set that is closer to real questions.**
*Revealed:* **it found 23.7%.** The practice questions had been rewritten by a model that was looking at the page,
so they used the same words as the page. Real questions do not.

**7.3 Read the failures, one by one.** Two causes stood out.

| Cause | Example | Fix |
|---|---|---|
| The year was not understood | A question says "FY2018", the report says "2018". A question about 3M returned a report by MGM Resorts. | Write the year out before searching |
| All reports look alike | A company writes nearly the same sentences every year | Work out the company and year first, and search only those reports |

**7.4 Measure again, fairly.** The questions were split by company. 100 were used to fix things. The other 50 were
only scored again at the end.

| | Right page in the top 5 |
|---|---|
| First version, on those 50 questions | 24% |
| **Fixed version, on the same 50** | **51%** |

**7.5 Try the second judge here too.**
*Revealed:* it did not help on the practice questions, so it was left out. A part that works in one place may not
work in another.

**What step 7 taught:** an easy test makes you confident and wrong. 51% that you can believe is worth more than
99% that you cannot.

---

## Step 8: Answer, and prove it

**Goal:** a real answer, with proof, or an honest "I don't know".

**8.1 Let a language model read the 20 best pages.** It has to answer from those pages only, and copy the words it
relied on.

**8.2 Check every quote with ordinary code.** If the copied words are not on that page, the quote is thrown away.
If no quote is left, no answer is shown.
*Revealed:* once it copied 11,164 where the page says 11,162. The check caught a single wrong digit.

**8.3 Ask questions that have no answer.** 30 of them: companies that are not in the collection, years that are
missing, and things that companies do not publish.

**8.4 First run.**
*Revealed:* **it refused 15 out of 15 of them, a perfect score, and it was a bug.** Too many requests had been sent
at once, so some failed, and the code counted "no reply" as "I don't know". Now a failed request stops the whole
measurement. The repeated run also refused 15 out of 15, this time for real.

**8.5 Try different settings** on 100 practice questions.

| Setting | Right | Wrong | No answer |
|---|---|---|---|
| 10 pages | 68 | 8 | 24 |
| 20 pages | 77 | 11 | 12 |
| 20 pages, and the model rewrites the question first | 79 | 17 | 4 |

*Revealed:* rewriting gave the most right answers, and also the most wrong ones. It had almost stopped saying
"I don't know".

**8.6 Decide what a mistake costs.** With money, a confident wrong number is worse than no answer. So a right answer
earns 1 point and a wrong one costs 2. This was fixed *before* the next run, so the rule could not be chosen to
suit the result.

**8.7 Read the wrong answers, and improve the instructions.** Two rules were added: give a clear yes or no when
asked for a judgement, and do not answer a smaller question than the one asked.
*Revealed:* with 20 pages, searching the question as written now earned 57 points and rewriting it first 56. That is
a tie, so the simpler one was kept: 20 pages, no rewriting.

**8.8 The real exam.** 50 questions about other companies, asked once.

| Result | Questions |
|---|---|
| **Right** | **32 (64%)** |
| Wrong | 7 |
| "I don't know" | 11 |

When it does answer, it is right 82% of the time. All 15 questions without an answer were refused. One question
costs about a third of a cent.

**8.9 Check the marker.** Another language model had marked the answers. So I marked the same 39 answers myself,
without seeing its marks.
*Revealed:* we agreed on 33 of 39. Most answers are right, so two markers often agree by luck. Allowing for that,
the agreement is only moderate, and a second person should check before anyone relies on the number.

**What step 8 taught:** be suspicious of perfect scores, and decide the rules before you see the result.

---

## Step 9: Find out where it fails

**Goal:** know the weak spots before somebody else finds them.

**9.1 Where do good products get lost?** Counted over 2,000 practice queries.

| What happened | Queries |
|---|---|
| A right product is in the top 10 | 1,484 |
| Nobody knows, because nothing in the top 10 has a grade | 364 |
| The second judge had a right product and put it too low | 73 |
| One was found, but too far down for the second judge to see | 58 |
| None was found in the top 1,000 | 21 |

*Revealed:* "platform shoes" scores 0, although it shows platform shoes. Nobody had graded those ones.

**9.2 What do the worst searches look like?**

| Problem | Example | What came back |
|---|---|---|
| Typing mistakes | "carhartt sunshaed" | Hats and trousers |
| Limits | "items under 5 dollars" | Products with those words in the title |
| Two meanings | "big game spices" (for cooking wild animals) | Board games |

**9.3 Why were 11 exam questions not answered?**

| Reason | Questions |
|---|---|
| The right page was not found | 5 |
| The company gives the year another name. The question says 2023, and the company calls it "fiscal 2022" | 3 |
| The right answer was "none", and it said "I can't find it" | 3 |

These look fixable. But the questions have now been read, so a fix has to be measured on new ones.

**9.4 Start it from nothing.** A fresh copy was downloaded and started with one command.
*Revealed:* it works. But after an update, Docker quietly keeps running the old version, so the instructions now
say how to avoid that.

---

## The same lessons, again and again

1. **Look at real examples before tuning.** The easy test said 99%. The real one said 24%.
2. **Do not trust a perfect score.** Both times, something was hiding behind it.
3. **Test the real thing, not only a small copy.** The crash, the mixed-up searches and the overwritten file all
   slipped past the tests.
4. **Keep an exam you have not seen.** The practice score was 77%. The exam score was 64%, and that is the one to
   report.
5. **Measure every part where it is used.** For products, the combination beat every single method. For company
   reports, the second judge did not help, so it was left out.

## Want more detail?

| If you want | Read |
|---|---|
| Every choice, and what else was possible | [Decision log](DECISIONS.md) |
| Every measurement | [Findings](FINDINGS.md) |
| Every bug, and its lesson | [Bug diary](BUG_DIARY.md) |
| The failures with examples | [Where it fails](FAILURES.md) |
| The calculations by hand | [BM25](bm25-trace.md), [nDCG](ndcg-trace.md), [HNSW](hnsw-trace.md), [combining scores](fusion-trace.md), [reports](filings-trace.md) |
