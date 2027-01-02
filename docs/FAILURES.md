# Where it fails, and why

Products are counted on the 2,000 dev queries with `uv run python benchmarks/product_failures.py`.
Filings use the 50 test questions, asked once, whose numbers are in the [findings](FINDINGS.md).

## Product search

**At which step is the right product lost?** Every query has at least one product labelled Exact.

| What happened | Queries |
|---|---|
| An Exact product is in the top 10 | 1,484 |
| Nothing in the top 10 has a label, so nobody knows | 364 |
| The re-ranker had an Exact product and put it below 10 | 73 |
| One was found, but too low to reach the re-ranker | 58 |
| None in the top 1,000 | 21 |

So 152 of 2,000 queries are known failures. Another 364 cannot be judged. "Platform shoes" scores 0.00,
although its first results are platform shoes, because none of those products was ever labelled.

**Which queries do worst?** nDCG@10 over labelled results only, so missing labels are not punished.

| Queries | Count | BM25 | Full system | Gain over BM25 |
|---|---|---|---|---|
| All | 2,000 | 0.622 | 0.691 | 0.069 [0.061, 0.077] |
| 1 or 2 words | 372 | 0.538 | 0.619 | 0.082 [0.062, 0.102] |
| 3 to 6 words | 1,475 | 0.644 | 0.712 | 0.068 [0.059, 0.077] |
| 7 words or more | 153 | 0.607 | 0.660 | 0.054 [0.027, 0.080] |
| With a number | 426 | 0.625 | 0.696 | 0.071 [0.053, 0.088] |
| With "no", "not", "without", "non" or "except" | 178 | 0.509 | 0.572 | 0.063 [0.035, 0.090] |
| With a word found in fewer than 5 products | 157 | 0.457 | 0.573 | 0.116 [0.081, 0.153] |

The kinds overlap. The full system beats BM25 on all of them, and gains most where BM25 has no matching
word. It is not better on every single query: on 586 of the 2,000 it scores lower than BM25 alone.

**What the worst queries look like.** The eight worst of each kind were read by hand. The negation example is
from milestone 4.

| Cause | Query | What came back |
|---|---|---|
| Misspelt | "carhartt sunshaed" | Carhartt hats and trousers, no sunshade |
| Spanish words, English index | "carpeta 4 anillas" (a ring binder) | carpets |
| A limit, read as words | "items under 5 dollars" | products with "under 5 dollars" in the title |
| Negation | "hdmi cable without ethernet" | the first result before re-ranking has Ethernet |
| Two meanings | "big game spices" | board games and puzzles. BM25 alone did better, 0.30 against 0.00. |
| Not about a product | "scheduled delivery items" | gift cards |

- **Negation** has no easy fix here. "No" and "not" are removed from BM25 queries as stop words. It needs a filter on attributes, which this catalogue does not have.
- **Limits** such as price and age need fields to filter on. Prices are not in the dataset.
- **Spelling** is the cheapest to fix: correct a word that few products contain towards a common one. That
  would have to leave brand names and model numbers alone.

## Filings: finding the page

Dev questions, from milestone 7. Of 59 with a page missing in the top 5:

| What happened | Questions |
|---|---|
| Right filing, wrong page | 45 |
| Some of several pages found | 7 |
| Filing not in the top 5 | 5 |
| Filing removed by the company and year filter | 2 |

A question rarely names the page it needs. "Does Boeing have an improving gross margin" needs the income
statement and never says so. Reading 20 pages instead of 5 hides part of this. Letting the model rewrite the
question found more pages, but the answers scored no better.

## Filings: answering

18 of the 50 test questions were not answered correctly.

| Cause | Questions | Whose fault |
|---|---|---|
| The evidence was not among the 20 pages, and it declined | 5 | search |
| The evidence was missing, and it gave an incomplete answer anyway | 2 | search, then the model |
| It had the evidence and declined, because the company names the year differently | 3 | the prompt |
| It had the evidence and declined, because the right answer is "none" | 3 | the prompt |
| Another definition or reading than the reference | 3 | open to debate |
| The question names no company | 1 | the question |
| The reference does not match the filing | 1 | the dataset |

**Example: right, then refused.** The question asks which share of Ulta Beauty's FY2023 stock repurchases fell
in the fourth quarter. The model worked out $328.1 million of $900.0 million, 36.5%. The reference is 36%. It
then declined, because Ulta calls the year that ended in January 2023 "fiscal 2022".

**Example: "none" is an answer.** Asked which debt securities Ulta Beauty has registered on an exchange, the
model read the page that lists only common stock. It said that the sources cannot answer this. The right answer
is that there are none.

**Example: two right answers.** JPMorgan's value per share is $82.31 by book value and $66.56 by tangible book
value. The filing prints both. The system chose the first and the reference wants the second.

**What never went wrong** in these runs: no answer was given for the 15 questions that the filings cannot
answer, and every quote shown was on its page, because
code removes the others.

## What I would try next

Each needs new test questions, because these have now been read.

1. Give the model each company's fiscal calendar, so "FY2023" can mean what the company calls fiscal 2022.
2. Let it answer "none" when a page lists everything of a kind and the thing is not there.
3. Recognise which financial statement a question needs, and search those pages first.
4. Correct spelling in product queries.

Examples of questions are from [FinanceBench](https://github.com/patronus-ai/financebench) (CC BY-NC 4.0)
and the [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache-2.0).
