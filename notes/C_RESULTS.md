# Phenotypes and step C (the denoising model): results

4 December 2026. Exploratory. Plan: `C_PLAN.md` and its amendments, fixed
before training. The team's exact 2,984 hard and 2,984 clean queries, lists,
local graphs, scoring and bootstrap (5,000 resamples over overlap groups, seed
20261119).

## Headline

- **Neither change helps.** Phenotypes leave the summed model where it was,
  SapBERT phenotype names cost about 2 points, and extra rounds of feeding the
  top picks back in cost 3 to 4 points.
- **The summed query-first R-GCN (`qf_sum`, 42.7%) remains the best model
  here**, 1.0 point below fine-tuned MOTIF alone.

## C0: a better round 1

`qf_sum`'s precision on the inner slices, by rank: 0.750, 0.675, 0.615, 0.558,
0.527. Precision@5 = 0.625, so the 0.60 bar is cleared and k = 5, with those
five values as the picks' weights. On held-out queries the round-1 picks were
63% right (hard) and 69% (clean), matching the slices.

## Phenotypes (seed 11)

| Arm | Hard input | Clean input |
| --- | --- | --- |
| `qf_sum` (seed 11) | 42.56% [39.13, 46.15] | 46.48% [42.65, 50.42] |
| + phenotype and disease nodes | 42.39% [38.98, 46.01] | 46.22% [42.51, 50.10] |
| + phenotypes with SapBERT names | 40.47% [37.48, 43.65] | 44.18% [40.86, 47.66] |

| Comparison, hard input | Points |
| --- | --- |
| Phenotypes − `qf_sum` | −0.17 [−0.49, +0.15] |
| Phenotypes with names − `qf_sum` | −2.09 [−2.75, −1.43] |
| Names − no names (both with phenotypes) | −1.92 [−2.60, −1.28] |

- The interval rules out any phenotype gain above about 0.15 points. Only 1 in
  8 pathway proteins has a direct phenotype link, and the routes through
  diseases are long, which fits.
- SapBERT names hurt on phenotypes as they did on proteins (−4.9 there).

## Step C: three rounds (seeds 11, 17 and 31)

| Arm | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| `dqf` (corruption-trained, soft weights) | 42.10% | 40.24% | 39.11% |
| `dqf_hard` (same model, weights of 1) | 42.10% | 40.17% | 39.03% |
| `qfsum_rounds` (`qf_sum`, no corruption training) | 42.69% | 40.43% | 38.70% |

Hard input. Clean input follows the same pattern (`dqf` 46.11%, 43.85%,
42.72%).

| Comparison, hard input | Points |
| --- | --- |
| `dqf` round 3 − round 1 | −3.00 [−3.74, −2.30] |
| `dqf` round 2 − round 1 | −1.86 [−2.34, −1.40] |
| `dqf` round 1 − `qf_sum` | −0.59 [−0.93, −0.27] |
| `dqf` round 3 − `dqf_hard` round 3 (soft vs hard weights) | +0.08 [+0.01, +0.15] |
| `dqf` round 3 − `qfsum_rounds` round 3 (corruption training) | +0.41 [−0.15, +1.00] (clean +0.70 [+0.19, +1.28]) |
| `qfsum_rounds` round 3 − `qf_sum` | −3.99 [−5.00, −3.07] |

**Why the rounds hurt:**

| | Round 1 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| Picks added that are real members (hard, `dqf`) | 63% | 42% | |
| Hidden members on the list (hard, `dqf`) | 14.8 | 14.6 | 14.5 |
| List length | 115 | 119 | 124 |

- Rebuilding the rules' list from the enlarged inputs makes it longer but
  holds slightly fewer hidden members. The wrong picks pull it away from the
  pathway faster than the right ones bring new members in.
- Round 2's picks are only 42% right, so errors compound.
- The break-even estimate behind the 0.60 bar (about 1.2 points per right
  input, 1.7 per wrong one) was too generous. It came from adding a fifth input
  to four real ones; added picks are worth less, and wrong ones cost more once
  they reshape the list.
- Corruption training made the later rounds degrade a little less (about
  +0.4 hard, +0.7 clean), soft weights barely mattered (+0.08), and both cost
  0.6 points in round 1.

## Notes

- **Decisions taken with results visible.** Step C's go-ahead came after `qf`
  failed the 0.60 bar; C0 then showed `qf_sum` clearing it on the slices. The
  phenotype nodes were restricted (hub cap 50, the two-protein rule) and cut to
  seed 11 after measuring graph sizes, before training.
- **A look at held-out queries before scoring.** Step C's smoke test ran two
  of fold 0's held-out queries through three rounds with a `qf_sum` checkpoint.
  Nothing was changed afterwards.
- **A restart.** Step C's training first ran two processes with two threads
  each on two cores, about six times slower; it was stopped after one or two
  epochs, set to one thread, and restarted from scratch. No result came from
  the first start.

## Checks

- Every arm, seed and round covers exactly the team's 2,984 queries in each
  condition.
- `qfsum_rounds` round 1 equals `qf_sum`'s step-B scores on every query, which
  checks the inference path end to end.
- Before training, all-ones weights reproduced the plain forward pass exactly,
  and a weight of 0.3 changed the scores (summed messages, unlike the earlier
  averaging layer).
- Each checkpoint's SHA-256 and the code fingerprint are verified before
  scoring.

## Files

`C_PLAN.md`, `c0.py`, `pheno.py`, `dqf.py`, `c_compare.py`, `pheno_queue.sh`,
`dqf_queue.sh`; `out/qf/c0.json` and `c0_slice_picks.csv`; `out/qf/pheno/`
(rows, `compare.json`, checkpoints and logs in archives); `out/qf/dqf/` (rows
by round, pick precision, `compare.json`, checkpoints and logs in archives).
The phenotype graph additions (`aug_fold*.pkl`, 2.9 GB) are rebuilt by
`pheno.py aug FOLD` and are not copied.
