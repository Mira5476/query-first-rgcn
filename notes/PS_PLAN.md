# Step 1: one pass per seed, combined by rank (plan, fixed before it trains)

Written 4 December 2026, about 06:05, with every earlier result visible
(`QF_RESULTS.md`: the query-first model `qf` at 39.54% hard, 42.93% clean).
Exploratory. Same queries, candidate lists, local graphs, scoring and team
comparison as `QF_PLAN.md`; only what is listed here changes.

## The model (`ps`)

- `qf`'s network unchanged (six EvidenceDrop R-GCN layers with residual and
  layer norm, the same head), but each pass marks **one** seed: that seed's
  node starts at the learned query vector, which is added back at every layer;
  every other node starts at zero.
- The anonymous query node's links to the five seeds are removed, so the five
  passes cannot share a hub.
- Five passes per query, one per seed. Each pass scores every listed candidate.

## Training

- Each pass from a **real member** is trained to rank the pathway's listed
  members above its listed non-members (the same pairwise loss). The decoy's
  pass is not trained, since it carries no signal about the pathway. Which
  input is the decoy is known only for training queries; it is never used at
  scoring.
- Everything else as `QF_PLAN.md`: 20 epochs cycling draws 20 to 23, batches of
  32 queries, AdamW 0.001, weight decay 0.0001, clipping 1.0, best inner-slice
  epoch kept (validated with the primary combination below).
- Seed 11 on folds 0 to 4. Seeds 17 and 31 wait for the user.

## Combining the five passes (fixed now)

- Within each pass, each visible listed candidate gets its rank (1 = best).
- **Primary: the 4th-best rank** across the five passes. A candidate must rank
  well from at least four seeds, so one bad pass (the decoy's) is outvoted.
  Ties go to the lower mean rank, then the team's fixed key.
- **Beside it:** the mean rank, and the mean score, across the five passes.
- **Decoy check:** for each hard query, the pass whose ranking agrees least
  with the other four (lowest Spearman correlation with their mean rank) is
  called the outlier. Reported: how often it is the decoy (chance 20%).

## Reported

`ps` (each combination) beside `qf` seed 11 and the team's arms, hard and
clean, on identical queries; paired differences `ps − qf` and
`ps − motif_alone`; the decoy cost (clean − hard) for `ps` against `qf`'s 3.4
points.

## Stopped, 4 December 2026, 06:45 (the user's decision)

Folds 0 to 3 ran out of memory when two trained at once (exit 137); fold 4
finished alone (kept epoch 17, slice 0.369 against `qf`'s 0.386 on the same
fold's slice). Stopped before rerunning 0 to 3 and before any held-out scoring,
because by the team's records the decoy-handling ceiling is 1.72 points (P24/
P25 oracle) and five separate MOTIF passes gained +0.41 to +0.56 with intervals
including zero (P11 to P15). Not scored; nothing about `ps` is reported beyond
this note.
