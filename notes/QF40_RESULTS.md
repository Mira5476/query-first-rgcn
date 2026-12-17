# `qf_sum` at 40 epochs: results

4 December 2026. Plan: `QF40_PLAN.md`, fixed before training. The team's
exact 2,984 hard and 2,984 clean queries, candidate lists, local graphs,
scoring and bootstrap (5,000 resamples over overlap groups, seed 20261119).

## Verdict

**Parity with fine-tuned MOTIF alone, by the rule fixed in advance.** The
summed query-first R-GCN trained for 40 epochs reaches **43.77%** Recall@20
with one wrong input, against MOTIF's 43.66%: **+0.11 points, 95% interval
[−0.38, +0.61]**, nominal 98% [−0.49, +0.70]. The 95% interval lies entirely
within ±1.0 point. The model is EvidenceDrop's R-GCN layer with summed messages, started from
the query and trained from scratch on about 2,000 queries per fold, with no
pretraining.

## Results

| Arm | Hard input | Clean input | Per seed, hard (11 / 17 / 31) |
| --- | --- | --- | --- |
| Team: MOTIF + rules | 44.65% [40.84, 48.75] | 48.66% [44.63, 52.86] | 44.66 / 44.62 / 44.68 |
| **`qf_sum_40`** | **43.77% [40.22, 47.52]** | **47.54% [43.70, 51.54]** | 43.84 / 43.62 / 43.84 |
| Team: MOTIF alone (fine-tuned, pretrained) | 43.66% [39.97, 47.70] | | 43.68 / 43.58 / 43.73 |
| `qf_sum` (20 epochs) | 42.69% [39.25, 46.32] | 46.54% [42.79, 50.41] | 42.56 / 42.43 / 43.08 |
| Team: learned rules | 38.63% [35.04, 42.36] | | 38.55 / 38.62 / 38.72 |

| Contrast | Points | 95% | Nominal 98% |
| --- | --- | --- | --- |
| **`qf_sum_40` − MOTIF alone (hard)** | **+0.11** | **[−0.38, +0.61]** | [−0.49, +0.70] |
| `qf_sum_40` − `qf_sum` (hard) | +1.08 | [+0.78, +1.38] | [+0.73, +1.44] |
| `qf_sum_40` − MOTIF + rules (hard) | −0.88 | [−1.40, −0.40] | [−1.52, −0.32] |
| `qf_sum_40` − learned rules (hard) | +5.14 | [+4.27, +5.95] | [+4.14, +6.09] |
| `qf_sum_40` − `qf_sum` (clean) | +1.00 | [+0.75, +1.25] | [+0.70, +1.29] |
| `qf_sum_40` − MOTIF + rules (clean) | −1.13 | [−1.57, −0.69] | [−1.64, −0.59] |

- Kept epochs: 24 to 40 (median 37); 4 of the 15 runs kept epoch 40, so some
  were still improving.
- MOTIF alone has no recorded clean-input result, so parity is judged on hard
  input only, as fixed.
- Still 0.9 points below MOTIF with the rules; the overlap diagnostics
  (`OVERLAP_RESULTS.md`) suggest the 20-epoch model adds nothing to the
  team's combined system, and this run does not retest that.

## Checks

- Every seed covers exactly the team's 2,984 queries in each condition.
- 16 held-out queries rebuilt from scratch and rescored with the saved
  checkpoints reproduce the saved hit counts exactly.
- `qf_sum_40` starts from `qf_sum`'s initial weights at each seed; checkpoints
  and code fingerprints verified before scoring; `qf.py` and `qf2.py`
  unchanged.

## Files

`QF40_PLAN.md`, `qf3.py`, `qf3_queue.sh`, `qf40_compare.py`;
`out/qf/step_b40/` (rows per seed, `compare.json`, logs; checkpoints in
`runs_qf_sum_40.tar`).
