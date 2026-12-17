# `qf_sum` at 40 epochs: does it match MOTIF without pretraining? Plan, fixed before it trains

Written 4 December 2026, 18:15, at the user's request, with every earlier
result visible (`qf_sum` 42.69% hard at 20 epochs; `qf_40` +0.81 over `qf`).
Exploratory. The team's exact queries, candidate lists, local graphs, scoring
and bootstrap, as in `QF_PLAN.md` and `NEXT_PLAN.md`.

## Arm

- **`qf_sum_40`:** `qf_sum` (summed messages, EvidenceDrop's R-GCN layer with
  residual and layer norm, six layers, the same head and loss) trained for 40
  epochs instead of 20, cycling draws 20 to 23 ten times. Everything else as
  `qf_sum`: batches of 32 queries, AdamW 0.001, weight decay 0.0001, clipping
  1.0, best inner-slice epoch kept (earliest on a tie). Seeds 11, 17, 31 on all
  five folds, initial weights identical to `qf_sum`'s at each seed.

## Reported

- Recall@20, hard (primary) and clean, beside `qf_sum`, MOTIF alone, MOTIF +
  rules and the learned rules, on identical queries.
- **`qf_sum_40` − MOTIF alone**, paired by query (a pathway's value is its mean
  over draws and seeds), the team's group bootstrap (5,000 resamples over
  overlap groups, seed 20261119), 95% interval and nominal 98% interval.
- `qf_sum_40` − `qf_sum`, the same way; kept epochs.

## Equivalence rule (fixed now)

**Report parity with fine-tuned MOTIF alone (43.66% hard) only if the 95%
interval of (`qf_sum_40` − MOTIF) lies entirely within ±1.0 point.**
Otherwise report the difference as it is.
