# Names on the team's 256-candidate lists: plan, fixed before computing (no network training)

Written 5 December 2026, 04:00, at the user's request, with every earlier
result visible (on the ~115 lists: system + `qf_sum` + SapBERT +0.78
[+0.43, +1.13]; with the prefix rule instead +0.53; prefix reproduces 68% of
the SapBERT gain). Exploratory. Only the team's 746 training pathways are
used; **the 125 reserved pathways are not touched.**

**Every names arm uses information from outside the graph:** gene-symbol
names (SapBERT vectors of the names, and symbol-prefix family names).

## Reference and gate

- **Reference:** the team's P31 system B (MOTIF + rules + path evidence on the
  256-candidate list; 46.14% hard, 49.75% clean), from the saved P31 score files
  (`results/scores/fold*_seed*.npz`: B's score for each of the 256 candidates,
  the candidate IDs and their member labels, hard and clean, seeds 11/17/31).
- **Gate:** rebuild every query's top 20 from P31's B scores (ties by
  `kg.tie`) and compare its hit count with the team's recorded per-query
  `motif_rules_evidence_256` rows, hard and clean, every seed. **Stop if any hit
  count differs.**

## Inputs per candidate (on P31's 256-candidate lists)

- `system`: P31's B score (per seed).
- `sapbert_sim`: mean of the candidate's four highest cosine similarities to the
  five inputs' SapBERT name vectors (missing vector: 0), as before.
- `prefix`: the number of the five inputs sharing the candidate's gene-symbol
  prefix (letters before the first digit), as in `NAMES_PLAN.md`.
- `qf_sum_40`: each query's own fold's `qf_sum_40` model, run on a local graph
  built by the team's recipe around the inputs and the 256 listed candidates.
  **This is outside its training conditions:** it was trained on ~115-candidate
  lists.

## Arms (the team's P25 combiner, `fusion.py` unchanged; 2 torch threads)

Cross-fitted as in amendment 3: for fold k and seed s, fitted on the other four
folds' hard queries (their existing out-of-fold scores), seed s; applied to
fold k's hard and clean queries. Ranked by combiner score, ties by `kg.tie`.

| Arm | Inputs |
| --- | --- |
| `comb_sys` (control) | system |
| A | system + `sapbert_sim` |
| **B (primary)** | system + `sapbert_sim` + `prefix` |
| C | system + `sapbert_sim` + `prefix` + `qf_sum_40` |

## Primary contrast and rule (the team's, fixed now)

- **B − system** (hard input), paired by query; the team's group bootstrap
  (5,000 resamples over overlap groups, seed 20261119); 95% and nominal 98%
  intervals.
- **Adopt** if at least +1.0 point and the 95% lower end above zero. If the 95%
  interval is above zero but the gain is under 1.0: **"positive, below the
  team's threshold"**. If the 95% interval includes zero: "no gain shown". If it
  lies below zero: "a loss".
- **Clean-input safeguard:** B − system on clean input is reported; a 95%
  interval entirely below zero is flagged as a loss on all-genuine input.
- **Secondary:** A − system, C − system, B − A, C − B, and each arm − `comb_sys`.

## Caveat (fold leak)

Each training query's system and `qf_sum_40` scores come from models fitted on
folds that include the evaluation fold (the P25 second-order dependence; P26:
full nesting left P25's fusion gain essentially unchanged, +0.89 against
+0.85). The name scores involve no training.

Results go in `NAMES256_RESULTS.md`.
