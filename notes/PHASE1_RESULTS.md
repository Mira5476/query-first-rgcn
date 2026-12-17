# Phase 1: results

6 December 2026, 02:05. Plan: `PHASE1_PLAN.md`, fixed before anything was computed.

The inner slices picked every kept epoch. The held-out folds were used only for the five gated comparisons below. The 134 development and 125 reserved pathways were not touched.

**Verdict: no arm is kept, so there is no combined run, and the Phase 1 model is the reference `qf_sum_40` (43.77% hard).** It is the starting point for Phase 3.
- **80 epochs and width 128** each gained about +0.2 points, with 95% intervals just above zero. That's below the +0.5 bar.
- **The listwise loss** changed nothing.
- **Longer candidate lists** made Recall@20 worse, even though they hold more of the answers. At 512 the drop is reliable on hard input: −0.78 [−1.35, −0.28].

## Gated comparisons (held-out folds, 2,984 hard and 2,984 clean queries, paired by query)

Each value is a query's Recall@20, averaged over seeds 11, 17 and 31. Intervals come from the team's group bootstrap (5,000 resamples over overlap groups, seed 20261119).

| Arm (one change) | Hard | Clean | **Hard − reference** [95%] (nominal 98%) | Clean − reference [95%] | Kept? |
|---|---|---|---|---|---|
| Reference `qf_sum_40` | 43.77 [40.22, 47.52] | 47.54 [43.70, 51.54] | — | — | — |
| `ep80`: 80 epochs | 43.98 [40.42, 47.80] | 47.72 [43.86, 51.72] | **+0.22 [+0.02, +0.41]** (−0.01, +0.44) | +0.18 [+0.02, +0.36] | no: below +0.5 |
| `listwise`: softmax cross-entropy | 43.68 [40.15, 47.42] | 47.40 [43.57, 51.36] | **−0.09 [−0.29, +0.10]** (−0.32, +0.14) | −0.14 [−0.32, +0.05] | no |
| `list256`: 256-candidate lists | 43.45 [39.88, 47.28] | 47.51 [43.72, 51.47] | **−0.32 [−0.73, +0.03]** (−0.83, +0.09) | −0.02 [−0.51, +0.40] | no |
| `list512`: 512-candidate lists | 42.99 [39.39, 46.75] | 47.25 [43.43, 51.28] | **−0.78 [−1.35, −0.28]** (−1.47, −0.18) | −0.29 [−0.94, +0.24] | no |
| `w128`: width 128 | 43.98 [40.38, 47.77] | 47.63 [43.78, 51.64] | **+0.21 [+0.01, +0.39]** (−0.03, +0.43) | +0.09 [−0.07, +0.24] | no: below +0.5 |

- **Rule (fixed in the plan):** keep an arm if the hard difference is at least +0.5, its 95% lower end is above zero, and the clean difference's 95% upper end is not below zero. No arm met the first condition, and the clean safeguard held for all five.
- **Multiplicity:** there were five comparisons, each at 95% with no correction. The two +0.2 gains would not clear zero at the nominal 98% level.

Per seed (hard / clean):

| Arm | Seed 11 | Seed 17 | Seed 31 |
|---|---|---|---|
| Reference | 43.84 / — | 43.62 / — | 43.84 / — |
| `ep80` | 44.10 / 47.77 | 43.80 / 47.66 | 44.05 / 47.72 |
| `listwise` | 43.71 / 47.48 | 43.62 / 47.44 | 43.70 / 47.27 |
| `list256` | 43.50 / 47.51 | 43.16 / 47.33 | 43.69 / 47.70 |
| `list512` | 43.24 / 47.24 | 43.01 / 47.43 | 42.71 / 47.07 |
| `w128` | 43.89 / 47.62 | 44.28 / 47.65 | 43.76 / 47.61 |

The reference's per-seed hard values are from `QF40_RESULTS.md`; this report did not tabulate its clean values per seed.

Per fold (hard):

| Fold | Reference | `ep80` | `listwise` | `list256` | `list512` | `w128` |
|---|---|---|---|---|---|---|
| 0 | 44.12 | 43.88 | 43.52 | 43.60 | 43.68 | 43.83 |
| 1 | 40.05 | 40.33 | 40.05 | 39.71 | 39.26 | 40.36 |
| 2 | 43.12 | 43.53 | 43.25 | 42.64 | 42.28 | 43.45 |
| 3 | 42.28 | 42.86 | 42.53 | 42.30 | 41.91 | 42.66 |
| 4 | 47.54 | 47.64 | 47.34 | 47.23 | 46.31 | 47.79 |

`ep80` and `w128` beat the reference in 4 of 5 folds, both losing in fold 0. `list512` is below the reference in all 5 folds.

## Longer lists: coverage and ceiling beside Recall@20 (held-out queries)

| List | Coverage, hard | Perfect-ordering ceiling, hard | Recall@20, hard | Coverage, clean | Ceiling, clean | Recall@20, clean |
|---|---|---|---|---|---|---|
| ~115 (reference) | 63.35 | 57.50 | 43.77 | 67.57 | 60.58 | 47.54 |
| 256 | 72.92 | 63.68 | 43.45 | 76.81 | 66.18 | 47.51 |
| 512 | 79.41 | 67.53 | 42.99 | 82.63 | 69.53 | 47.25 |
| Every member listed | 100 | 79.35 | | 100 | 79.35 | |

- **Definitions:** coverage is the share of a query's hidden members that are on its list (query mean). The ceiling is the query mean of min(20, listed hidden members) / hidden members. Both are properties of the lists, not of a model.
- **What the longer lists do:** going from ~115 to 512 candidates raises the ceiling by 10 points on hard input. Recall@20 still falls by 0.8, because the model ranks the added, lower-ranked candidates worse than the fixed list's cut helped it.

## Kept epochs, every run

| Fold | Seed | Reference (of 40) | `ep80` (of 80) | `listwise` | `list256` | `list512` | `w128` |
|---|---|---|---|---|---|---|---|
| 0 | 11 | 35 | 72 | 30 | 38 | 35 | 30 |
| 0 | 17 | 39 | 79 | 34 | 36 | 40 | 39 |
| 0 | 31 | 40 | 64 | 30 | 35 | 39 | 30 |
| 1 | 11 | 39 | 50 | 40 | 34 | 34 | 40 |
| 1 | 17 | 34 | 47 | 38 | 40 | 38 | 39 |
| 1 | 31 | 40 | 71 | 35 | 40 | 40 | 40 |
| 2 | 11 | 29 | 65 | 36 | 33 | 35 | 29 |
| 2 | 17 | 37 | 61 | 33 | 29 | 34 | 38 |
| 2 | 31 | 24 | 59 | 38 | 33 | 38 | 37 |
| 3 | 11 | 28 | 61 | 40 | 37 | 40 | 36 |
| 3 | 17 | 36 | 69 | 40 | 29 | 36 | 40 |
| 3 | 31 | 38 | 50 | 38 | 40 | 40 | 33 |
| 4 | 11 | 37 | 46 | 37 | 36 | 36 | 38 |
| 4 | 17 | 40 | 40 | 40 | 39 | 37 | 36 |
| 4 | 31 | 40 | 40 | 27 | 40 | 39 | 26 |
| **Min / median / max** | | 24 / 37 / 40 | 40 / 61 / 79 | 27 / 37 / 40 | 29 / 36 / 40 | 34 / 38 / 40 | 26 / 37 / 40 |
| **Runs at the final epoch** | | 4 | 0 | 4 | 4 | 4 | 3 |

- **`ep80`:** 13 of 15 runs chose an epoch after 40, and none chose 80. Fold 4's seed-17 and seed-31 runs kept epoch 40, so those two models are identical to the reference's.
- **The other 40-epoch arms:** 3 or 4 runs per arm kept the final epoch, as in the reference.

Mean wall time per run and peak memory:

| Arm | Wall time | Peak memory |
|---|---|---|
| `listwise` | 7.1 min | 1.9 GB |
| `ep80` | 14.3 min | 1.9 GB |
| `w128` | 16.2 min | 2.7 GB |
| `list256` | 14.3 min | 2.7 GB |
| `list512` | 27.0 min, one at a time | 4.3 GB |

## Checks

- **Reference:** reproduces 43.77% hard and 47.54% clean. Every arm covers exactly its 2,984 hard and 2,984 clean queries, matched one to one.
- **`ep80`:** epochs 1 to 40 repeated the reference's slice values exactly in all 15 runs (maximum difference 0).
- **Width builder:** at width 64 it gives exactly `qf_sum`'s weights and outputs for seeds 11, 17 and 31.
- **Wide lists:** the 256 list equals the team's `wide_pool`; the ~115 list (without the excluded proteins) ⊆ the 256 list ⊆ the 512 list; compact rows expand to arrays identical to `qf.build_row`'s (12 sampled training queries).
- **Code and checkpoints:** all 75 runs and the 5 row builds carry one code hash (`75761ced…`). Checkpoint hashes were verified before scoring.

## Disclosures

- **The first list512 attempts were killed for memory.** The queue first started list512 two at a time while the list256 scorer was running. Each list512 process needs about 3.2–4.3 GB, so the session's memory limit killed the first 11 attempts (exit 137). I stopped the queue, which terminated 2 more (exit 143).
  - None of them had finished or written a checkpoint or result. Their logs are kept in `out/phase1/logs/killed_oom/`.
  - As the plan provides, list512 was then rerun one run at a time with unchanged code. This changed only the wall time.
- **The scorer ran beside the training runs.** It scored each arm as soon as its 15 runs finished, which slowed those runs' wall time only.

## Files

- **Plan and code:** `PHASE1_PLAN.md`, `phase1.py`, `phase1_report.py`, `phase1_queue.sh`, `phase1_queue2.sh`, `phase1_scorer.sh`.
- **`out/phase1/`:**
  - `compare_{arm}.json` (levels, differences, per seed, per fold, verdict, kept epochs);
  - `combined_config.json` (the decision: nothing kept, no run);
  - `coverage.json` and `coverage_fold*.csv`;
  - `kept_epochs.csv`, `checks.json`;
  - `rows_{arm}_seed*.csv` (per-query held-out results);
  - run manifests `*_fold*_seed*.json` with every epoch's slice value;
  - logs.
- **Not saved to the Mac:** the 75 checkpoints (83 MB) and the wide-row caches (3.8 GB), which stay in the cloud workspace.
