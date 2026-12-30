# HNSW by hand

Both examples are checked by tests in `tests/test_hnsw.py`. Nodes sit on a circle, so distance is
just the angle between them. (The code uses 1 - cosine, which orders angles the same way.)

## Search

Nodes A to F are at 0, 20, 40, 60, 80 and 100 degrees. The query is at 75 degrees, and we want the
2 nearest with ef = 2.

```
layer 1:   A ------------- D
layer 0:   A -- B -- C -- D -- E -- F
           0   20   40   60   80  100
```

**Layer 1**, keeping only the closest node:

1. Start at the entry point A, 75 away.
2. A links to D, 15 away. That is closer, so move to D.
3. D links only back to A. Nothing is closer, so drop to layer 0 at D.

**Layer 0**, keeping the best 2:

| Step | Expand | Neighbours measured | Best 2 so far | Still to expand |
|---|---|---|---|---|
| start | | | D 15 | D 15 |
| 1 | D | C 35, E 5 | E 5, D 15 | E 5, C 35 |
| 2 | E | F 25, worse than D, dropped | E 5, D 15 | C 35 |
| 3 | stop: C at 35 is worse than our worst, 15 | | **E 5, D 15** | |

The answer is E, D, which is correct. It took 5 distances (A, D, C, E, F) and never looked at B.
On 6 nodes that saves little. On 1.2 million it is the difference between a few thousand distances
and 1.2 million.

A larger ef means more candidates survive step 3, so the search looks further before stopping. That
is the recall and speed dial.

## Insert: choosing which neighbours to link

A new node is at 0 degrees and may keep 2 links. Its search found P at 10, Q at 14 and R at -20.

1. P is closest. Keep it.
2. Q is 14 from the new node but only 4 from P. A search can reach Q through P, so skip it.
3. R is 20 from the new node and 30 from P. Nothing chosen covers that side, so keep it.

The links are P and R. Taking the 2 nearest would have given P and Q, both on the same side, with no
way to reach R's side.
