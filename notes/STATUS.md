# Pathway task: status

**7 December 2026, 03:55: stopped by the user. No further experiments. Phase 3c was planned but stopped before any result: no stage-1 output was read, and the stage-2 gate rebuild was stopped after 6 of 15 held-out sets with no evaluation (`PHASE3C_PLAN.md`, status section). `SUMMARY.md` now covers experiments 1 to 19. Nothing is running.**

**7 December 2026, 03:45: Phase 3a failed its rule (res512 − reference −0.67 [−1.21, −0.12], user's report; `PHASE3A_RESULTS.md`), so Phase 3b is off. Phase 3c (the cascade) planned (`PHASE3C_PLAN.md`): stage 1 = 3a's residual model nested over the team's 15 held-out sets (45 Colab runs, `phase3c_stage1.py`, CPU-tested); stage 2 = the team's system with MOTIF unchanged (never trained on stage-1 lists), the stage-1 top-115 lists swapped in at scoring. Waiting for: the upstream MOTIF download (github.com/HxyScotthuang/MOTIF @ 30b2ff3c) for the stage-2 gate, and the stage-1 lists from Colab.**

**6 December 2026, 06:00: Phase 4 done (`PHASE4_RESULTS.md`, plan `PHASE4_PLAN.md`). Neither DepMap score passes the per-pick screen (hard): co-essentiality −9.25 [−13.37, −6.27], co-expression −10.83 [−14.94, −7.27] against the system's next ranks (both beat random). No combiner arm, no Phase 3c candidate. Coverage matches the user's check (10,569 / 10,783 / 10,559). The expression file name is DepMap's pre-2025 naming: release 26Q3 to be confirmed by the user.**

**6 December 2026, 05:00: duplicate audit and names correction (`AUDIT_DUPLICATES.md`). Only the names test on the 256 lists had duplicated queries (each 4 times); refitted, its primary B − system is +0.85 [+0.37, +1.36] (recorded +0.93), verdict unchanged (positive, below threshold); corrected values in `NAMES256_RESULTS.md`, and `SUMMARY.md` notes the correction. Amendment 3, parity parts 1 and 2, the ~115 names arms and the systematic screen had none; no other number changes. Every combiner fit now goes through `combiner_guard.py`, which refuses repeated (query, seed). Waiting for Phase 3a from Colab.**

**6 December 2026, 04:35: systematic screens done (`SYSTEMATIC_RESULTS.md`, plan `SYSTEMATIC_PLAN.md` with amendment 1). Neither new score passes the per-pick screen (firing novel picks − system's next ranks, hard): GO complex completion −6.20 [−9.57, −2.85], mined rules −12.19 [−17.25, −7.20]; no combiner arm. Found and corrected: the names test's combiners were fitted on 4× duplicated queries; corrected system + SapBERT +0.90 [+0.40, +1.41] (recorded +0.95), still positive below threshold; arms B and C not rerun. Phase 3a waiting on Colab.**

**6 December 2026, 03:05: Phase 3a planned and written (`PHASE3A_PLAN.md`, `phase3a.py`), not run here: the user runs it on a Colab GPU. CPU tests only (`out/phase3a_tests/`): rows match the cached ones (fold 0, all 10,536 rows), the model starts exactly at the rules, initial weights equal qf_sum's, resume is exact. Waiting for the Colab results.**

**6 December 2026, 02:05: Phase 1 done (`PHASE1_RESULTS.md`, plan `PHASE1_PLAN.md`). No arm kept: ep80 +0.22 [+0.02, +0.41], width 128 +0.21 [+0.01, +0.39] (both below +0.5), listwise −0.09 [−0.29, +0.10], 256 lists −0.32 [−0.73, +0.03], 512 lists −0.78 [−1.35, −0.28]. No combined run; the Phase 1 model is qf_sum_40 (43.77%), the starting point for Phase 3. Nothing is running.**

**5 December 2026, 10:00: Phase 0 done (`PHASE0_RESULTS.md`, plan `PHASE0_PLAN.md`). Learning curve: 100% − 75% = +0.33 [−0.04, +0.65], not data-limited by the rule, so Phase 3 goes first. Misses on the inner slices: 41.9% of hidden members are not on the ~115 list; perfect ranking of the lists would give 60.3% (vs 47.2%). GPU probe ready in `probe/`, to be run by the user. Nothing is running.**

**5 December 2026: final. Names on the 256 lists: +0.93 [+0.48, +1.41], positive, below the team's threshold (`NAMES256_RESULTS.md`). Whole record: `SUMMARY.md`. Nothing is running and nothing further is planned to run.**

**4 December 2026, 20:15: input screen done (`SCREEN_RESULTS.md`). No variant passes (best: `qf_sum_40` −2.01 [−3.02, −0.99] per pick vs the system's next ranks), so no combiner arm; evidence-specific models proposed, not run. Nothing is running.**

**4 December 2026, 20:00: full-system parity (`PARITY_RESULTS.md`, amendment 1). Gate passed (rules-only reproduced exactly, 0 of 8,952). `qf_sum_40` + rules 44.76% vs MOTIF + rules 44.65%: +0.11 [−0.30, +0.48], parity by the ±1.0 rule. Nothing is running.**

**4 December 2026, 19:35: `PARITY_RESULTS.md`. Part 1 (full-system parity) stopped at its gate: no strict MOTIF-alone per-candidate scores exist to reproduce 44.65%. Part 2: system + `qf_sum_40` through the combiner +0.26 [+0.13, +0.39]. Nothing is running.**

**4 December 2026, evening: `qf_sum_40` reaches 43.77%, parity with fine-tuned MOTIF by the rule fixed in advance (+0.11 [−0.38, +0.61]); `QF40_RESULTS.md`. Name signal: about two-thirds gene-symbol prefixes (`NAMES_RESULTS.md`). Nothing is running.**

**4 December 2026, 18:30: amendment 3 (post hoc) done (`OVERLAP_RESULTS.md`, third heading). Learned combiner with `qf_sum`: +0.04 [−0.06, +0.15], so no nested runs. With SapBERT name similarity (outside-graph): +0.78 [+0.43, +1.13]. Nothing is running.**

**4 December 2026, 18:10: amendment 2 done (`OVERLAP_RESULTS.md`, second heading). The rule says include `qf_text`; post-hoc random-list controls show neither `qf_text`'s nor `qf_sum`'s union gain exceeds a random list's, and fixed rank averages lower recall. Combiner decision waiting on the user. Nothing is running.**

**4 December 2026, 17:35: overlap diagnostic done (`OVERLAP_RESULTS.md`, plan `OVERLAP_PLAN.md` with amendment 1). Primary contrast +1.46 [+1.07, +1.87]: the rule says build the combiner. Nothing is running.**

**4 December 2026, evening: phenotypes and step C done (`C_RESULTS.md`, plan `C_PLAN.md`). Neither helps; `qf_sum` (42.7%) remains the best model. Nothing is running.**

**4 December 2026, mid-morning: steps A and B done (`STEP_AB_RESULTS.md`, plan `NEXT_PLAN.md`). `qf_sum` reaches 42.7%, 1.0 below MOTIF alone. Step C not built (precision@5 0.54 < 0.60). Step 1 (`ps`) stopped after fold 4, unscored. Nothing is running.**

**4 December 2026, later: the query-first R-GCN (with and without SapBERT) is trained, scored and written up in `QF_RESULTS.md` (plan: `QF_PLAN.md`). Nothing is running.**

**4 December 2026: seed 11 trained on all five folds, scored, deletion test
run. Results in `RESULTS.md`.** Seeds 22 and 33 wait for the user. The
earlier record below is kept as written.

**4 December 2026, morning: done.** Seeds 11, 22 and 33 trained, scored and
deletion-tested on the rebuilt protocol; seed 11 trained and scored on the
team's exact protocol (`TEAM_PLAN.md`). All results in `RESULTS.md`. Nothing
is running and nothing is queued.

**4 December 2026, 00:49: the user asked for seeds 22 and 33.** Same
settings as seed 11 (1,950 steps, 2 threads, folds 0 to 4). Added before any
seed 22 or 33 result exists: the deletion test also runs on seeds 22 and 33,
and the three seeds are combined by averaging each pathway's value over the
seeds before the group bootstrap, with each seed's own value beside it.

## Paused 3 December 2026, 21:12

Paused at the user's request (usage limit). Nothing has trained beyond one
throwaway timing probe (seed 999, deleted). No result of this task exists yet.

## Done

- `PLAN.md`: the plan, fixed before training.
- `data/pathway_subgraph.csv`: kg.csv filtered to protein, function and
  pathway records (SHA-256 `e948e2eb…`). Counts match the slides exactly:
  10,849 proteins, 171,815 interacting pairs, 48,837 function links, 1,005
  targets.
- `protocol.py` → `out/protocol.json`, `out/queries.npz`: 623 overlap
  groups; 126 targets reserved (unopened); 879 scored over 5 folds (176,
  176, 176, 176, 175). The slides scored 746 — the team's code dropped about
  134 more for a reason the slides don't give. 26 decoys needed a widened bin.
- `model.py`, `metrics.py`, `baselines.py`, `train.py`, `tests.py`: built.
  9 tests pass (`python3 -m pytest tests.py -q`).

## Decision added before training

- Every fold graph also drops the reserved targets' memberships (and their
  overlap partners'), so the reserve stays clean for a later test.

## Step budget, chosen by the user (3 December 2026, 23:43), before any real run

Seed 11 on folds 0 to 4, 1,950 steps each, 2 threads, validation every 50
steps and at step 1,950, best inner-slice check kept. Seeds 22 and 33 are
not run unless the user asks.

## Next, in order

1. **Set the step budget.** Timing probe: 0.28 s a step on 2 CPU threads,
   almost all of it the full-graph encode (fwd + bwd 0.28 s; batch
   building 0.009 s). At 50 steps the loss was 0.296 and slice Recall@20
   0.004, so 50 steps is far too few. A 45-minute budget gives about 650
   steps for 15 runs (5 folds × 3 seeds), or about 1,950 for seed 11 alone.
   Underfitting sank EvidenceDrop's base runs, so the open choice is: seed
   11 on all folds with the longer budget first, or a longer probe on fold
   0's inner slice to see where the curve flattens. Record the choice here
   before the first real run.
2. Train: `python3 train.py FOLD SEED STEPS --threads 2`.
3. Write `evaluate.py`: held-out folds, one wrong and none wrong, the
   drop-the-odd-one reading, baselines, group bootstrap.
4. Write `deletion.py`: the deletion test as `PLAN.md` fixes it.
5. Check the numbers and write `RESULTS.md`.

## Where to run it

The cloud workspace ran the probe (2 CPUs, 7 GB). Your Mac's Linux VM is too
small (3 GB). On the Mac itself, from this folder, install
`requirements.txt`-style deps (torch, numpy, pandas, scipy, pytest) and change
`SUBGRAPH` in `protocol.py` to `data/pathway_subgraph.csv`.
