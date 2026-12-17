# Screening extra combiner inputs: plan, fixed before computing (no network training)

Written 4 December 2026, 20:00, at the user's request, with every earlier
result visible (amendment 3: `qf_sum` new picks − system's next ranks = −3.3
[−4.7, −2.1] points per pick; `comb_sys_qf40` +0.26). Torch with **2 threads**
throughout. The team's exact 2,984 hard queries and ~115-candidate lists;
matched seeds 11, 17, 31.

## Variants screened

1. **`qf`** (relation-wise mean, 20 epochs), **`qf_sum`** (summed, 20 epochs),
   **`qf_sum_40`** (summed, 40 epochs): the saved checkpoints, each query
   scored by its own fold's model.
2. **Leave-one-input-out (`loo_1` … `loo_5`):** `qf_sum_40` rescored five times
   per query, each time with the query node's link to one input removed (both
   directions), so that input no longer starts the search. `loo_i` drops the
   input in presentation position i. The positions are in the team's random
   presentation order, so the five variants are exchangeable; each is screened
   as its own input, as asked.

## The screen (amendment 3's per-pick test)

For each hard query and seed: k = the variant's top-20 proteins not in the
system's top 20; (a) those k new picks; (b) the system's ranks 21 to 20+k;
(c) k random visible listed candidates outside the system's top 20 (seed
[781, path, draw, seed, variant index]). Member rate per pick = hidden members
÷ picks, pooled over queries and seeds; the team's group bootstrap of the
pooled ratio (5,000 resamples over overlap groups, seed 20261119), 95% and
nominal 98% intervals. Reported: a, b, c, **a − b**, a − c, mean k. Clean
input as a secondary result.

## Rule (fixed now)

**A variant enters a learned-combiner arm only if its new picks' member rate
beats the system's next ranks, with the 95% interval of (a − b) entirely above
zero.**

## Then

- **If anything passes:** one combiner arm with the system plus every passing
  variant, the team's P25 recipe (`fusion.py` unchanged), cross-fitted as in
  amendment 3 (fit on the other four folds' hard queries, seed s), against
  amendment 3's arms (`comb_sys`, `comb_sys_qf`) and the system alone, hard and
  clean; team bootstrap.
- **If nothing passes:** propose, without running, evidence-specific
  query-first models (interactions only, functions only, memberships only).

Results go in `SCREEN_RESULTS.md`.
