# Steps A and B: results

4 December 2026. Exploratory. Plan: `NEXT_PLAN.md`, fixed before any of it
ran. Same 2,984 hard and 2,984 clean queries as the team's records, the
team's candidate lists, local graphs, scoring and bootstrap (5,000 resamples
over overlap groups, seed 20261119). Step 1 (one pass per seed) was stopped
after fold 4 and is not scored (`PS_PLAN.md`).

## Headline

**Summing messages brings the query-first R-GCN to within a point of MOTIF.**
`qf_sum` reaches 42.7% Recall@20 with one wrong input, +3.2 points over `qf`.
That is 1.0 point below fine-tuned MOTIF alone (43.7%), 2.0 below MOTIF with
the rules (44.7%), and 4.1 above the team's learned rules (38.6%). The three
seeds agree within 0.7 points.

**Step C is not built.** Round-1 precision@5 is 0.54, below the 0.60 rule
fixed in advance.

## Step A (no training)

- **Round-1 precision@5 on the inner slices: 0.541** (15 runs, 0.484 to 0.569;
  seeds 0.541, 0.542, 0.542). About 2.7 of the top 5 are recorded members.
  Below 0.60, so the denoising model is not built.
- **Three-seed rank average of `qf`:** 39.79% hard, 43.17% clean; +0.24
  [+0.14, +0.35] over the single seeds.

## Step B

| Arm | Hard input | Clean input | Per seed, hard (11 / 17 / 31) |
| --- | --- | --- | --- |
| Team: MOTIF + rules | 44.65% [40.84, 48.75] | 48.66% [44.63, 52.86] | 44.66 / 44.62 / 44.68 |
| Team: MOTIF alone | 43.66% [39.97, 47.70] | | 43.68 / 43.58 / 43.73 |
| **`qf_sum` (summed messages)** | **42.69% [39.25, 46.32]** | **46.54% [42.79, 50.41]** | 42.56 / 42.43 / 43.08 |
| `qf_40` (40 epochs) | 40.35% [37.16, 43.81] | 43.67% [40.38, 47.22] | 40.38 / 40.43 / 40.24 |
| `qf` three-seed rank average | 39.79% [36.66, 43.18] | 43.17% [39.90, 46.75] | |
| `qf` | 39.54% [36.43, 42.91] | 42.93% [39.69, 46.47] | 39.60 / 39.56 / 39.47 |
| Team: learned rules | 38.63% [35.04, 42.36] | | 38.55 / 38.62 / 38.72 |

Paired differences, hard input (clean in brackets where reported):

| Comparison | Points |
| --- | --- |
| `qf_sum` − `qf` | +3.15 [+2.41, +4.03] (clean +3.61 [+2.76, +4.61]) |
| `qf_40` − `qf` | +0.81 [+0.59, +1.03] (clean +0.74 [+0.51, +0.99]) |
| Three-seed average − `qf` | +0.24 [+0.14, +0.35] |
| `qf_sum` − MOTIF alone | −0.97 [−1.64, −0.32] |
| `qf_sum` − MOTIF + rules | −1.96 [−2.71, −1.26] (clean −2.12 [−2.73, −1.52]) |
| `qf_sum` − learned rules | +4.06 [+3.13, +4.95] |

## Notes

- **Still improving at the end.** `qf_sum` kept epoch 20 in 7 of its 15 runs,
  and `qf_40` kept epoch 38 or later in 8. Summed messages at 40 epochs is
  the obvious untested combination.
- **Inner-slice means** (selection data, not results): `qf` 0.422,
  `qf_sum` 0.459, `qf_40` 0.433.
- `qf_sum` starts from exactly `qf`'s initial weights at each seed, and
  `qf_40` is `qf` with more epochs, so both differences are paired by seed.
- The pathway-size cap is 79.4% and the best possible ordering of the ~115
  list is 57.5% (hard); `qf_sum` turns 74% of the list's ceiling into recall.

## Checks

- Every arm and seed covers exactly the team's 2,984 queries in each condition.
- 24 held-out queries rebuilt from scratch and rescored with the saved
  `qf_sum` and `qf_40` checkpoints reproduce the saved hit counts exactly.
- Each checkpoint's SHA-256 and the code fingerprint are verified before
  scoring; `qf.py` was not edited, so the `qf` runs still verify.

## Files

`NEXT_PLAN.md`, `PS_PLAN.md` (with its stop note), `step_a.py`, `qf2.py`,
`step_b_compare.py`, `ps.py`, `ps_compare.py`; `out/qf/step_a/`
(precision@5 per query, the averaged rows, summary), `out/qf/step_b/` (rows,
`compare.json`, logs; checkpoints in `runs_step_b_sum.tar` and
`runs_step_b_40.tar`), and `out/qf/ps/` (the stopped step 1's fold-4 run and logs).
