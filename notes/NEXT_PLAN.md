# Steps A to C: plan, fixed before any of it runs

Written 4 December 2026, 06:45, with every earlier result visible. Exploratory.
Same queries, lists, local graphs, scoring and team comparison as `QF_PLAN.md`.

## Step A: no training

1. **Round-1 precision@5 (the go/no-go for step C).** For each of `qf`'s 15
   kept checkpoints (3 seeds × 5 folds), score its own fold's inner slice (hard
   input, draws 20 to 23). Precision@5 = recorded members among the top 5
   listed, visible candidates ÷ 5. Averaged over draws, then pathways, then
   the 15 runs. Slices, not held-out folds, so the decision reads no test
   result. The slices also chose each run's epoch, so this is slightly
   optimistic; it is the only check that reads no held-out result.
   **Rule: step C is built only if this is at least 0.60.** Rough reasoning: a
   wrong added input costs about 1.7 points and a right one adds about 1.2
   (the team's P24/P25), so roughly 60% right is needed to break even.
2. **Three-seed average.** For each held-out query, rank the listed candidates
   by each seed's `qf` score, average the three ranks, ties by the team's key.
   Reported beside the single seeds' 39.5% and MOTIF, hard and clean.

## Step B: two cheap changes, each against `qf`

| Arm | Change from `qf` |
| --- | --- |
| `qf_sum` | Each relation's messages are summed instead of averaged (EvidenceDrop's layer otherwise unchanged, layer norm and residual kept). 20 epochs. |
| `qf_40` | 40 epochs instead of 20, cycling draws 20 to 23 ten times. Otherwise `qf`. |

Seeds 11, 17 and 31 on all five folds; best inner-slice epoch kept; two runs at
a time. Reported: hard and clean, paired differences against `qf` and MOTIF.

## Step C (only if step A's precision@5 ≥ 0.60)

The denoising model gets its own plan before it trains, built on `qf_sum`'s
layer (summed messages are needed for soft weights to matter), with 40 epochs
if `qf_40`'s mean slice score is above `qf`'s and 20 otherwise (slices only).
Controls fixed now: one round only, no corruption in training, and hard 0/1
attachment of the top picks. The candidate list is rebuilt each round with the
team's rules from the hard top picks.
