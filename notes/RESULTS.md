# Pathway task with the EvidenceDrop R-GCN: results

4 December 2026. Exploratory. Seeds 11, 22 and 33 on five folds of the
protocol in `PLAN.md`, rebuilt from the Traceable Graph Evidence slides; then
seed 11 on the team's own folds and queries (`TEAM_PLAN.md`). EvidenceDrop's
own code and locked results were not touched.

**Update, 4 December: a query-first version of the R-GCN reaches 39.5% on the team's exact queries, 4.1 points below MOTIF. See `QF_RESULTS.md`.**

## The answer, in two halves

**1. Ranking with one wrong input: weakly.** The R-GCN finds 10.7% of a
pathway's hidden members in its top 20 when one of the five inputs is a
decoy. That is 58 times chance (0.18%) and well above popularity (2.3%), but
about a third of what two untrained rules reach together (30.2%), and below
either rule alone. The decoy costs it 2.0 points (12.7% with no wrong input).
The three seeds agree within half a point.

**2. Verifying the evidence: yes.** For correct answers, deleting the three
records the model's attribution cites knocks 67.8% out of the top 20.
Deleting three comparable records knocks out 0.6%. The cited records are the
ones its answers depend on.

**On the team's exact queries, the gap to MOTIF is large.** Trained on the
team's folds and scored on their 2,984 queries, the R-GCN (seed 11) reaches
7.7%, against 43.7% for fine-tuned MOTIF alone and 46.1% for the team's full
system. On identical queries it sits 36.0 points below MOTIF.

## Recall@20 on the rebuilt protocol, three seeds

879 pathways in 523 overlap groups, 4 query draws each. A pathway's value is
its mean over draws, then seeds; 95% intervals over groups (10,000 draws,
seed 2026). Baselines have no training, so they are the same for every seed.

| Method | One wrong input | No wrong input | Per seed, one wrong (11 / 22 / 33) |
| --- | --- | --- | --- |
| Attainable maximum | 79.0% | 79.8% | |
| Two rules fused by rank | 30.2% [27.3, 32.9] | 34.2% [31.3, 37.0] | |
| Co-membership | 27.8% [24.9, 30.5] | 31.3% [28.3, 34.1] | |
| Network propagation | 18.2% [15.9, 20.5] | 21.3% [18.8, 23.8] | |
| **R-GCN, drop the odd one out** | **12.0% [10.1, 14.1]** | 13.2% [11.1, 15.5] | 11.6 / 12.4 / 12.2 |
| **R-GCN (primary)** | **10.7% [8.9, 12.6]** | 12.7% [10.6, 14.9] | 10.4 / 10.8 / 10.9 |
| Popularity | 2.3% [1.6, 3.0] | 2.4% [1.6, 3.2] | |
| Chance | 0.18% | 0.18% | |

Across the 15 runs (fold × seed), the R-GCN's one-wrong score runs from 6.8%
to 15.8%; most of that spread is between folds, not seeds.

Paired differences, one wrong input:

| Comparison | Difference (points) | Per seed |
| --- | --- | --- |
| R-GCN − two rules fused | −19.5 [−22.2, −16.7] | −19.9 / −19.4 / −19.3 |
| R-GCN − propagation | −7.5 [−10.3, −4.8] | −7.8 / −7.4 / −7.3 |
| R-GCN − popularity | +8.4 [+6.5, +10.5] | +8.1 / +8.5 / +8.7 |
| Drop the odd one − R-GCN | +1.35 [+0.98, +1.74] | +1.2 / +1.6 / +1.2 |
| R-GCN, no wrong − one wrong | +2.0 [+1.5, +2.5] | |

**Finding the decoy.** The model's least consistent input is the decoy 59.0%
of the time (59.4 / 59.0 / 58.8 by seed), against 20% by chance.

## The deletion test, three seeds

1,608 matched cases in 343 overlap groups (per seed 541, 520 and 547; the
rest had no correct answer in the top 20, and 7 had no comparable record).

| Deleted | Correct answers leaving the top 20 | Per seed |
| --- | --- | --- |
| The 3 cited records | 67.8% [61.2, 74.1] | 66.9 / 68.3 / 68.4 |
| 3 comparable records | 0.6% [0.2, 1.0] | 0.6 / 0.8 / 0.4 |
| Difference | 67.3 points [60.7, 73.4] | |

Of the 4,824 cited records, 2,375 are pathway memberships, 2,357 are
protein–function links and 92 are protein interactions. The model leans on
shared pathways and shared functions, and hardly at all on interactions.

## On the team's exact protocol, seed 11

The team's 746 training pathways in their 5 folds, their queries (draws 20 to
23, hard and clean), 10,843 candidates per query, hidden members = size − 5,
and their strict rule. The team's recorded arms are averaged over their three
seeds; the R-GCN has one. Intervals use the team's own bootstrap (5,000
resamples over overlap groups, seed 20261119).

| Method | Hard input | Clean input |
| --- | --- | --- |
| Team: full system (+ 256-candidate list) | 46.14% [42.24, 50.31] | 49.75% [45.66, 53.94] |
| Team: MOTIF + rules + path evidence | 45.68% [41.85, 49.78] | 49.19% [45.13, 53.39] |
| Team: MOTIF + rules | 44.65% [40.84, 48.75] | 48.66% [44.63, 52.86] |
| Team: MOTIF alone (fine-tuned) | 43.66% [39.97, 47.70] | |
| Team: learned rules | 38.63% [35.04, 42.36] | |
| **R-GCN, drop the odd one out** | **8.38% [6.64, 10.40]** | 9.24% [7.42, 11.36] |
| **R-GCN** | **7.69% [5.96, 9.68]** | 8.60% [6.79, 10.70] |

Paired differences on identical queries, hard input:

| Comparison | Difference (points) |
| --- | --- |
| R-GCN − learned rules | −30.9 [−34.5, −27.7] |
| R-GCN − MOTIF alone | −36.0 [−39.9, −32.7] |
| R-GCN − full system | −38.5 [−42.4, −35.0] |
| Drop the odd one − R-GCN | +0.70 [+0.42, +0.98] |
| R-GCN, clean − hard | +0.92 [+0.60, +1.28] |

- **Per fold, hard input:** 7.6%, 4.8%, 7.7%, 11.1%, 7.6%.
- **Slide 6's fold:** on fold 0, seed 11, the recorded fine-tuned MOTIF is
  42.81% (the slide's 42.8) and the R-GCN 7.57%.
- **Finding the substitute:** the least consistent input is the substitute
  49.1% of the time, against 20% by chance.
- **Training:** kept steps 950 to 1,950, kept slice scores 0.071 to 0.147,
  10.3 to 11.1 minutes a run.
- **Lower than the rebuilt protocol's 10.7%.** The two protocols differ in
  ways that could matter, none tested. The team's graph carries memberships
  of training pathways only (22,928 records; no development, reserved or
  out-of-range pathways), where the rebuilt graph keeps every pathway not
  held out. And a hard query here excludes the replaced member rather than
  counting it as hidden.

## Training

1,950 steps per run, best inner-slice check kept. Kept steps ranged from
1,050 to 1,950 and kept slice scores from 0.099 to 0.171 over the 15 runs;
each took 8.4 to 10.4 minutes on 2 threads. The training loss fell to about
0.01 while slice recall rose until roughly step 1,000 and then wandered. One
possible reason, untested: random proteins are easy negatives, so the loss
soon stops rewarding the top-20 ordering. EvidenceDrop saw something similar
with its negatives.

## Notes and limits

- **Rebuilt protocol.** The first part uses this task's own folds and draws:
  879 pathways scored and 10,844 candidates per query. The team's code, read
  afterwards, explains both differences from the slides: it splits the 1,005
  pathways into 746 training, 134 development and 125 reserved, and it
  excludes 6 proteins per query (the 5 drawn members and the substitute).
- **A look before all folds finished.** A smoke test of `evaluate.py` scored
  8 of fold 0's held-out pathways while seed 11's folds 1 to 4 were training,
  and the deletion script's smoke test used 3 of the same 8. Nothing was
  changed afterwards; both smoke outputs are kept in `out/`.
- **Added after seed 11's results, before seeds 22 and 33 had any:** the
  deletion test on seeds 22 and 33, and the three-seed combination.
- **The comparable records** are drawn at random from all records of the same
  kind that can reach the same vectors. Most of those carry little weight, so
  this control is easier to beat than one using the next-most-cited records.
  The slides' control knocked out 14%, against 0.6% here.
- **Attribution is a gradient**, a first-order estimate. The deletion test is
  what checks it.
- **Recall counts recorded members only.** An unrecorded true member counts as
  a miss.

## Checks

- 9 pre-training tests pass, including the copied layer matching EvidenceDrop's
  original exactly and no target leaking into its fold's graph.
- `check.py` recomputes seed 11's summary from the raw rows (max difference
  1e-16), 60 R-GCN recalls by a plain sort from the saved checkpoints, and 30
  co-membership recalls by brute-force counting (both max difference below
  1e-15).
- All 15 runs used the same code fingerprint; every checkpoint's SHA-256 is
  verified before scoring.

- **Team protocol:** the rebuilt split equals the recorded one (746 pathways,
  every fold and group); the recorded arms' levels recompute to the README's
  to two decimals; the R-GCN covers exactly the recorded 2,984 queries; and
  `team_check.py` recomputes 40 R-GCN hit counts from the saved checkpoints
  with a plain sort, with no difference.

## Files

`PLAN.md`, `TEAM_PLAN.md`, `STATUS.md`; code: `protocol.py`, `model.py`,
`metrics.py`, `baselines.py`, `train.py`, `evaluate.py`, `deletion.py`,
`combine.py`, `check.py`, `tests.py`, `team_run.py`, `team_compare.py`,
`run_all.sh`, `run_more.sh`, `queue.sh`. In `out/`: the protocol and draws,
`runs/` (15 checkpoints, manifests, logs), `eval_seed*.csv` and
`deletion_seed*.csv` with summaries, `combined_summary.json`, and `team/`
(the team-protocol runs, rows and comparison).
