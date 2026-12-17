# Phase 0: results

5 December 2026, 10:00. Plan: `PHASE0_PLAN.md`, written before anything was computed. Phase 0 ran on CPU and used the inner validation slices only. No held-out-fold result was computed or read, and the 134 development and 125 reserved pathways were not touched.

**Verdict: not data-limited, so Phase 3 goes first.** 100% of the training pathways beat 75% by **+0.33 points [−0.04, +0.65]**. That misses both conditions of the rule fixed in advance (at least +0.5, with the 95% lower end above zero).

## 1. Learning curve (`qf_sum`, 40 epochs, recipe unchanged)

All 60 runs finished (exit 0), produced by one version of the code (one code hash, checked by the report). Each run used 1 torch thread, 2 runs at a time. Half A chose the kept epoch; half B was scored. Half B held 245 (fold, pathway) units (folds 0–4: 60, 45, 54, 46, 40).

| Training subset | Training pathways, mean (range) | Training queries, mean | Recall@20 on half B | 95% interval |
|---|---|---|---|---|
| 25% | 129.7 (114–156) | 519 | 41.60 | [37.17, 45.85] |
| 50% | 254.7 (228–271) | 1,019 | 42.79 | [38.21, 47.01] |
| 75% | 381.2 (342–434) | 1,525 | 43.69 | [38.99, 47.90] |
| 100% | 498.6 (455–520) | 1,994 | 44.02 | [39.20, 48.38] |

The intervals on the levels are wide because pathways differ a lot from one another. The differences below are paired by (fold, pathway), so they are much tighter.

| Step | Difference (points) | 95% interval | Gain per doubling of training pathways |
|---|---|---|---|
| 50% − 25% | +1.18 | [+0.69, +1.59] | 1.22 |
| 75% − 50% | +0.90 | [+0.58, +1.20] | 1.55 |
| **100% − 75%** (the rule) | **+0.33** | **[−0.04, +0.65]** | 0.86 |
| 100% − 25% | +2.42 | [+1.59, +3.15] | — |

- **Fitted slope:** a least-squares line through the four levels against log2(training pathways) gives **+1.28 points per doubling**. The last step falls below that line.
- **Gains shrink:** +1.18, +0.90, then +0.33 per step, consistent with the curve flattening, though the interval on the last step is wide.
- **Figure:** `out/phase0/learning_curve.png`.

Per fold (Recall@20 on half B):

| Fold | 25% | 50% | 75% | 100% | 100% − 75% |
|---|---|---|---|---|---|
| 0 | 39.94 | 42.17 | 43.08 | 43.64 | +0.56 |
| 1 | 36.36 | 36.87 | 37.96 | 38.02 | +0.06 |
| 2 | 39.55 | 40.26 | 41.09 | 40.88 | −0.21 |
| 3 | 50.00 | 50.98 | 51.69 | 52.42 | +0.73 |
| 4 | 43.12 | 44.36 | 45.36 | 45.93 | +0.57 |

**Caveats:**
- **Epochs are fixed, so steps are not.** A 25% subset gets about a quarter of the optimiser steps that 100% gets, so the curve mixes more data with more updates. If anything, this makes the curve look steeper than the effect of data alone; it doesn't weaken the verdict.
- **The 40-epoch budget may still bind.** At every size, about half the runs kept epoch 38, 39 or 40 (25%: 8 of 15; 50%: 6; 75%: 6; 100%: 7). Epoch 40 itself was kept in 3–4 runs per size. This bears on Phase 3's epoch count. It doesn't change the rule's outcome.
- **Subsets overshoot their target size.** Subsets are whole overlap groups, so large groups push them past the target fraction (ranges above). The x-axis uses the actual mean count.
- **These are inner-slice numbers.** The 100% level (44.02) is on half B of the inner slices and is not comparable to the held-out 43.77.

Files: `out/phase0/curve_fold{k}_f{f}_d{d}.csv/.json` (60 runs: per-query scores, manifests with every epoch's half-A check), `curve_results.json`, `learning_curve.png`, `queue.log`.

## 2. Where the misses are (descriptive, inner slices)

`qf_sum_40`'s saved checkpoints (seeds 11, 17, 31; checkpoint hashes verified), each fold's model on its own fold's full inner slice, hard input, draws 20 to 23. These slices chose the kept epochs, so the figures are slightly optimistic. Each hidden member (recorded members minus the six excluded proteins) is counted once per query and seed, and shares are pooled over hidden-member occurrences.

**Planned breakdown (PHASE0_PLAN.md)**, as % of hidden-member occurrences:

| Hidden members | Queries | Pathways | Recovered (top 20) | Ranks 21–40 | Ranks 41+ | Not on the list |
|---|---|---|---|---|---|---|
| 5–10 | 728 | 141 | 58.91 | 6.63 | 4.82 | 29.64 |
| 11–20 | 532 | 110 | 43.66 | 9.53 | 8.30 | 38.51 |
| 21–40 | 440 | 87 | 43.46 | 15.01 | 7.11 | 34.42 |
| 41–95 | 264 | 54 | 23.47 | 11.75 | 10.34 | 54.44 |
| **All** | 1,964 | 392 | **38.22** | **11.64** | **8.22** | **41.92** |

124,332 hidden-member occurrences in all (1,964 queries × 3 seeds). The ~115-candidate list is the union of the team's top 64 by vote and top 64 by walk.

**Post-hoc decomposition (not in the plan; descriptive, from the same rows).** The team's Recall@20 divides hits by *all* hidden members. So when a query has more than 20, no ranking can recover them all, and part of "ranks 21–40 / 41+ / not on the list" is that 20-slot cap rather than an error. Each query's hidden members split exactly into four parts:

- **recovered:** hidden members in the top 20;
- **ranking shortfall:** min(20, hidden members on the list) − recovered, i.e. top-20 slots taken by non-members although enough members were on the list;
- **list shortfall:** min(20, hidden) − min(20, on the list), i.e. slots lost because the members were not retrieved;
- **20-slot cap:** hidden − min(20, hidden).

| Hidden members | Recovered | Ranking shortfall | List shortfall | 20-slot cap | Mean Recall@20 | …with perfect ranking of the list | …ceiling with 20 slots |
|---|---|---|---|---|---|---|---|
| 5–10 | 58.91 | 11.45 | 29.64 | 0 | 59.20 | 70.76 | 100 |
| 11–20 | 43.66 | 17.83 | 38.51 | 0 | 44.32 | 61.97 | 100 |
| 21–40 | 43.46 | 12.90 | 12.77 | 30.86 | 44.03 | 57.19 | 71.49 |
| 41–95 | 23.47 | 7.63 | 3.72 | 65.19 | 25.10 | 33.08 | 36.79 |
| **All** | 38.22 | 11.74 | 16.71 | 33.34 | **47.19** | **60.28** | **85.12** |

In the first four columns the unit is the hidden-member occurrence. The last three columns are query-level means of the team's Recall@20 (hits / hidden), pooled over folds and seeds. They're optimistic in the same way as above, so 47.19 is not comparable to the held-out 43.77.

**Reading (descriptive):**
- On these slices, ranking the current lists perfectly would raise mean Recall@20 by about 13 points (47.2 → 60.3).
- Retrieving every member onto the list as well would raise it by about 25 more (→ 85.1). Above 85.1 nothing can be gained under Recall@20.
- The list shortfall is concentrated in the small pathways: 30% of hidden members in the 5–10 band and 39% in the 11–20 band are not on the list.
- Above 40 hidden members, the cap dominates (65%), and the list loses only 4%.
- Only a model that scores beyond the ~115 list (a wider list, or the whole-graph approach timed in part 3) can reach the list shortfall. A better ranker can reach only the ranking shortfall.

Files: `out/phase0/misses_rows.csv` (one row per fold × seed × query), `misses_results.json` (planned), `misses_decomposition.json` (post hoc, labelled).

## 3. GPU timing probe: ready

`probe/` holds `colab_probe.py`, `PROBE_README.md`, and the team's `config.py`, `data.py`, `retrieval.py` and `data/edges.npz`, copied unchanged (SHA-256 checked against the team's repo). Upload the folder as it is; the README gives the sizes, the Colab and Mac commands, and the caveats.

- **Device:** cuda, then mps, then cpu; `--device` overrides.
- **a.** `qf_sum` training on the team's local query graphs, batch 32, 50 timed steps after 3 warm-up steps.
- **b.** A whole-graph query-conditioned forward + backward pass over fold 0's strict-masked graph: 15,727 nodes (10,849 proteins, 4,132 function terms, 746 training-pathway nodes, of which fold 0's have no edges) and 822,504 directed edges (PPI 343,630; function 48,837 × 2; membership 18,785 × 2; inverses included). 6 layers, summed messages, widths 64 and 128 × 4 and 16 queries.
- **Output:** seconds per step, peak memory, and projected hours for Phase 3 (5 × 3 × 40 × ⌈2,000 / batch⌉ steps) and Phase 2 (`--pretrain-sets` × `--pretrain-epochs` / batch steps), for each measurement.
- **Save and resume:** each finished measurement is written to `probe_out/probe_results.json` and skipped on rerun; part a checkpoints model and optimiser every 10 steps.
- **CPU test here (correctness only, `--quick`, run at low priority beside the curve runs):**
  - both parts ran and the projections printed;
  - a rerun skipped both finished measurements;
  - a run interrupted after its step-50 checkpoint resumed at step 50, finished with 50 timed steps and removed its checkpoint.
  The CPU timings are not results.
- **Not timed:** building the local graphs (part a); hiding each query's own pathway from that query alone in the whole graph (part b, a per-query mask over the 37,570 membership edges).

## Disclosures

- The probe's CPU tests ran beside the first three curve runs, at low priority. That slowed those runs' wall time; their results are computed the same way.
- The decomposition in part 2 was added after the planned breakdown was computed and is labelled post hoc. It's arithmetic on the saved rows; nothing new was scored.
- Nothing here used a held-out fold. Phase 0 makes no claim about held-out performance.
