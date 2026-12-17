# Full-system parity, and the 40-epoch model through the combiner: plan, fixed before computing (no network training)

Written 4 December 2026, 19:20, at the user's request, with every earlier
result visible (`qf_sum_40` 43.77%; amendment 3's combiners). Every run uses
**torch with 2 threads**, so near-ties resolve as in amendment 3.

## 1. Full-system parity (`qf_sum_40` + rules vs MOTIF + rules)

- Through the team's P25 combiner recipe (`fusion.py`, unchanged), cross-fitted
  on existing out-of-fold scores, on the same ~115-candidate lists:
  - **A:** `qf_sum_40` + the two rules (vote, walk);
  - **B:** MOTIF + the two rules. **First reproduce the recorded 44.65%; stop if
    it doesn't match.**
- **Equivalence rule (fixed now):** report parity only if the 95% interval of
  (A − B), paired by query with the team's bootstrap, lies entirely within
  ±1.0 point.
- Caveat: a training query's `qf_sum_40` (and MOTIF) scores come from models
  fitted on folds that include the evaluation fold (amendment 3's fold leak).

## 2. Secondary: system + `qf_sum_40` through the combiner

- Amendment 3's recipe and cross-fitting with `qf_sum_40` in place of
  `qf_sum`: arms `comb_sys` (control) and `comb_sys_qf40`, against the system
  alone, hard and clean. Check first: `comb_sys` and the system rows must equal
  amendment 3's exactly (same scores, seeds and thread count).

## Stopped before computing: part 1 (4 December 2026, 19:25)

**B cannot be reproduced.** The combiner needs every candidate's strict,
out-of-fold MOTIF-alone score, and none is saved. The team's pipeline discards
its cross-fitted models; the recorded files hold only per-query hit counts
(`crossval_strict_rows.csv.gz`, P26, P27a, P27b), and P28's
`frozen_scores.npz` and P29's and P31's score files hold the combined system's
scores, not MOTIF's. Rebuilding them would mean refitting MOTIF. Also, the
team's B is fitted with nested folds: its training queries' rule scores are
rebuilt with both the query's fold and the evaluation fold deleted, which the
cached lists here do not reproduce. Part 1 is stopped at its gate; nothing in
it was computed. Part 2 does not depend on B and runs as written.

## Amendment 1, 4 December 2026, 19:40 (the user's decision, before anything below was computed)

Part 1 is replaced as follows. No network training.

- **Gate:** reproduce the team's rules-only combiner (`rules_only`, 38.63% hard)
  **exactly, per query**, with the rule scores rebuilt the team's nested way:
  for evaluation fold o, the combiner trains on every other fold j's hard
  queries with their candidate lists and vote/walk scores recomputed under
  `masked_membership(u, (j, o))` (both folds' memberships deleted), records
  built as the team's `_record` (rule scores as 32-bit floats, visible
  candidates, `kg.tie`), ordered as the team's `_crossval_one` (folds j
  ascending, then pathway, then draw); `fusion.fit(..., seed, 16, "pairwise")`
  with seeds 11, 17, 31; tested on fold o's hard queries under
  `masked_membership(u, (o,))`. The gate runs with **1 torch thread**, as the
  team's code sets and states its results reproduce exactly only
  single-threaded (`backbone.py`). **Stop if any query's hit count differs. The
  gate is not loosened.**
- **Arm A:** `qf_sum_40` + vote + walk (sources in the order of the team's
  `motif_rules`, with `qf_sum_40` in MOTIF's place), through the same combiner
  on the same nested training records and the same ~115-candidate lists, with
  **2 torch threads**. Each training query's `qf_sum_40` score comes from its
  own fold's model (trained on the other four folds, the evaluation fold
  included), run on that query's nested local graph; each test query's from
  its own fold's model, as before.
- **Reference B:** the team's recorded strict per-query `motif_rules` results
  (44.65% hard). Confirm first that they cover the same 2,984 hard queries for
  each seed.
- **Rule unchanged:** parity only if the 95% interval of (A − B), paired by
  query with the team's bootstrap (5,000 resamples over overlap groups, seed
  20261119), lies entirely within ±1.0 point. If it crosses ±1.0, report
  **"inconclusive"**, neither parity nor a difference.
- **Asymmetry, stated in the results:** A's training-query `qf_sum_40` scores
  are single-level out-of-fold; B is fully nested. For its likely size, P26:
  full nesting left P25's fusion gain essentially unchanged (+0.89 nested
  against +0.85).
- Clean input as a secondary result (the combiner trained on hard input,
  applied to clean, as the team's `motif_rules` clean arm).
