# Names on the team's 256-candidate lists: results

5 December 2026. Plan: `NAMES256_PLAN.md`, fixed before computing. No network
training; 2 torch threads. The team's 746 training pathways only; **the 125
reserved pathways were not touched.** **Every names arm (A, B, C) uses
information from outside the graph: gene-symbol names.**

## Correction (6 December 2026): the combiners were fitted on duplicated queries

- **What was wrong:** the held-out query table behind every combiner in this test held **each query 4 times** (71,616 entries instead of 17,904). `names256.py` listed each pathway once per draw and then looped over the draws again (`AUDIT_DUPLICATES.md`).
  - The copies were identical, so the averages and bootstrap intervals were computed correctly.
  - But **every combiner (`comb_sys`, A, B, C) was fitted on each training query repeated 4 times**, which is not the team's recipe.
- **The correction:** `names256_dedup.py` reruns the combiner stage unchanged on one copy of each query, through the shared duplicate guard (`combiner_guard.py`).
- **Checks:**
  - the system's rows equal the recorded run's on 17,904 of 17,904;
  - `comb_sys` and A equal the systematic screen's deduplicated controls on 35,808 of 35,808.
- **The record:** the original values below are kept as recorded and marked as fitted on duplicates.

| Arm | Hard, recorded (duplicates) | **Hard, corrected** | Clean, recorded | **Clean, corrected** | Corrected per seed, hard (11 / 17 / 31) |
|---|---|---|---|---|---|
| System (P31 B) | 46.14% | **46.14%** | 49.75% | **49.75%** | 46.18 / 46.10 / 46.15 |
| `comb_sys` (control) | 46.14% | **46.15%** | 49.77% | **49.76%** | 46.18 / 46.10 / 46.16 |
| A *(outside-graph)*: system + SapBERT | 47.09% | **47.04%** | 50.57% | **50.51%** | 47.09 / 47.00 / 47.03 |
| **B *(outside-graph)*: system + SapBERT + prefix** | 47.07% | **47.00%** | 50.55% | **50.52%** | 47.11 / 46.92 / 46.96 |
| C *(outside-graph)*: + `qf_sum_40` | 47.07% | **47.03%** | 50.71% | **50.67%** | 46.99 / 47.06 / 47.04 |

| Contrast | Hard, recorded | **Hard, corrected** [95%] (nominal 98%) | Clean, recorded | **Clean, corrected** [95%] |
|---|---|---|---|---|
| **B − system (primary)** | +0.93 [+0.48, +1.41] | **+0.85 [+0.37, +1.36]** (+0.28, +1.46) | +0.80 [+0.32, +1.33] | **+0.77 [+0.25, +1.32]** |
| A − system | +0.95 [+0.50, +1.42] | **+0.90 [+0.40, +1.41]** (+0.31, +1.52) | +0.82 [+0.33, +1.37] | **+0.76 [+0.25, +1.31]** |
| C − system | +0.92 [+0.46, +1.42] | **+0.89 [+0.38, +1.41]** (+0.29, +1.51) | +0.96 [+0.47, +1.51] | **+0.92 [+0.39, +1.50]** |
| B − A (prefix beyond SapBERT) | −0.02 [−0.09, +0.05] | **−0.04 [−0.13, +0.05]** | −0.02 [−0.10, +0.06] | **+0.01 [−0.08, +0.10]** |
| C − B (`qf_sum_40` beyond names) | −0.00 [−0.09, +0.09] | **+0.04 [−0.08, +0.15]** | +0.16 [+0.07, +0.25] | **+0.15 [+0.05, +0.25]** |
| `comb_sys` − system | −0.00 [−0.02, +0.01] | **+0.00 [−0.01, +0.01]** | +0.01 [−0.00, +0.03] | **+0.00 [−0.01, +0.01]** |

**The verdict, re-read by the same rule (adopt at +1.0 or more with the 95% lower end above zero):** the primary contrast is now **+0.85 [+0.37, +1.36]**. Its 95% interval is above zero, but the gain is under 1.0, so the verdict is again **positive, below the team's threshold**. The **clean safeguard shows no loss** (+0.77 [+0.25, +1.32]).

**What changed:** every names arm is about 0.03 to 0.08 points lower on hard input than recorded, and every reading is unchanged:
- the prefix rule still adds nothing beyond SapBERT;
- `qf_sum_40` still adds nothing on hard input once names are in, and a little on clean input (+0.15).

The sections below are the original record, from combiners fitted on duplicated queries.

## Verdict (as recorded; combiners fitted on duplicated queries)

**Positive, below the team's threshold.** The primary arm B (system + SapBERT
name similarity + symbol-prefix rule) gains **+0.93 points** over the team's
system B on hard input, 95% interval **[+0.48, +1.41]**, nominal 98% [+0.40,
+1.49]: the interval is above zero, but the gain is under the team's 1.0-point
bar. **The clean-input safeguard shows no loss** (+0.80 [+0.32, +1.33]).

## Gate: passed

Top 20s rebuilt from P31's saved system-B scores reproduce **every recorded
per-query hit count: 0 mismatches in 17,904** (2,984 queries × 3 seeds × hard
and clean); 46.14% hard, 49.75% clean. The candidate lists and member labels
rebuilt here match P31's on every query.

## Results (as recorded; combiners fitted on duplicated queries)

| Arm | Inputs | Hard input | Clean input | Per seed, hard (11 / 17 / 31) |
| --- | --- | --- | --- | --- |
| System (team's P31 B) | MOTIF + rules + path evidence, 256 list | 46.14% | 49.75% | 46.18 / 46.10 / 46.15 |
| `comb_sys` (control) | system | 46.14% | 49.77% | 46.18 / 46.08 / 46.16 |
| A *(outside-graph)* | system + SapBERT | 47.09% | 50.57% | 47.18 / 47.05 / 47.03 |
| **B *(outside-graph)*** | **system + SapBERT + prefix** | **47.07%** | **50.55%** | 47.16 / 46.97 / 47.08 |
| C *(outside-graph)* | system + SapBERT + prefix + `qf_sum_40` | 47.07% | 50.71% | 47.10 / 47.07 / 47.03 |

| Contrast | Hard input, 95% (nominal 98%) | Clean input, 95% |
| --- | --- | --- |
| **B − system (primary)** | **+0.93 [+0.48, +1.41]** ([+0.40, +1.49]) | +0.80 [+0.32, +1.33] |
| A − system | +0.95 [+0.50, +1.42] | +0.82 [+0.33, +1.37] |
| C − system | +0.92 [+0.46, +1.42] | +0.96 [+0.47, +1.51] |
| B − A (prefix beyond SapBERT) | −0.02 [−0.09, +0.05] | −0.02 [−0.10, +0.06] |
| C − B (`qf_sum_40` beyond names) | −0.00 [−0.09, +0.09] | +0.16 [+0.07, +0.25] |
| `comb_sys` − system | −0.00 [−0.02, +0.01] | +0.01 [−0.00, +0.03] |

- **On these lists the prefix rule adds nothing beyond SapBERT** (−0.02). On the
  ~115 lists it reproduced about two-thirds of SapBERT's gain on its own, so the
  two carry largely the same signal.
- **`qf_sum_40` adds nothing on hard input** once names are in (−0.00) and a
  little on clean input (+0.16). It was scored on 256-candidate lists, **outside
  its training conditions** (it was trained on ~115-candidate lists).
- The names gain is larger here than on the ~115 lists (+0.93 against +0.78 for
  system + `qf_sum` + SapBERT there): the longer list holds more members for the
  names to promote.

## Caveats

- **Fold leak:** each training query's system and `qf_sum_40` scores come from
  models fitted on folds that include the evaluation fold (the P25 second-order
  dependence; P26 found full nesting left P25's fusion gain essentially
  unchanged, +0.89 against +0.85). The name scores involve no training.
- **Outside-graph information:** most of the names signal is gene-symbol family
  naming (`NAMES_RESULTS.md`), which curators assigned partly from known
  function.
- Training pathways only; no development or reserved pathway was scored.

## Files

`names256.py`; `out/names256/gate.json`, `rows.csv`, `results.json`,
`run.log`; `data/p31_systemB_scores.npz` (P31's system-B scores and labels,
copied from its 15 score files) with `p31_systemB_scores_sources.json` (their
SHA-256). The cached per-query inputs (`qrows.pkl`) are not copied.
