# Pathway task: summary of every experiment

5 December 2026; brought up to date 7 December 2026 (experiments 13 to 19);
completed the same day with Phase 3a's full report and the GPU probe's console
record (experiments 13 and 15).
One file for the whole record of `pathway_task/`. Each entry
gives the question; whether the plan and decision rule were fixed before any
result of that experiment existed; the result with its 95% interval; the
verdict; and deviations. **Pre-declared results** (a plan or amendment
written before computing) are kept apart from **post-hoc results** (analyses
chosen after the related results were seen), and each is labelled.

Common ground for everything below:
- Data: PrimeKG, the team's reduced graph (10,849 proteins, 171,815
  interactions, 48,837 function links). EvidenceDrop's own code and locked
  results were never touched.
- Unless stated otherwise: the team's 746 training pathways in their five
  folds, cross-fitted (every query scored by models that never trained on its
  fold), draws 20 to 23, "hard" input (four real members plus one matched
  decoy), Recall@20 against recorded memberships. **No development pathway was
  scored and the 125 reserved pathways were never touched.**
- Intervals: the team's group bootstrap over overlap groups (5,000 resamples,
  seed 20261119) unless stated; differences paired by query.
- "System" = the team's combined system (MOTIF + rules + path evidence).
  Recorded team levels: learned rules 38.63%, MOTIF alone 43.66%, MOTIF + rules
  44.65%, + path evidence 45.68% (~115-candidate list), + 256-candidate list
  46.14%.

---

## Experiments, in order

### 1. The EvidenceDrop R-GCN on a rebuilt version of the slides' task (`PLAN.md`, `RESULTS.md`)

- **Question:** can EvidenceDrop's architecture (two-layer R-GCN, a trained
  vector per node, DistMult) rank pathway members with one wrong input, and can
  its evidence be verified?
- **Pre-declared:** yes, for seed 11 (`PLAN.md` before training; step budget
  chosen by the user before the first real run). Descriptive; no decision rule.
- **Result (rebuilt protocol: 879 pathways, all 10,844 candidates, 3 seeds):**
  10.7% [8.9, 12.6] with one wrong input (12.7% with none), against 30.2% for
  two untrained rules fused and 0.18% chance. Deletion test (attribution by
  gradient): removing the three cited records drops 67.8% [61.2, 74.1] of
  correct answers from the top 20, against 0.6% [0.2, 1.0] for comparable
  records (1,608 cases).
- **Verdict:** ranks weakly; cited evidence is what its answers depend on.
- **Deviations:** a smoke test scored 8 of fold 0's held-out pathways (and the
  deletion script 3 of them) while folds 1 to 4 trained; nothing was changed
  after. The deletion test on seeds 22 and 33 and the three-seed combination
  were added after seed 11's results and before seeds 22 and 33 had any. The
  rebuilt protocol differed from the team's (879 vs 746 pathways scored;
  10,844 vs 10,843 candidates), which reading the team's code later explained.
  The comparable-record control is weaker than the slides' (0.6% vs 14%).

### 2. The same R-GCN on the team's exact protocol (`TEAM_PLAN.md`, `RESULTS.md`)

- **Question:** how far is it from MOTIF on identical queries?
- **Pre-declared:** yes (written after reading the team's repository, before
  training). Gate passed: the rebuilt split equals the recorded one; recorded
  levels recompute to two decimals.
- **Result (seed 11, all 10,843 candidates):** 7.69% [5.96, 9.68]; − MOTIF
  alone −36.0 [−39.9, −32.7].
- **Verdict:** far below MOTIF.

### 3. The query-first R-GCN, with and without SapBERT names (`QF_PLAN.md`, `QF_RESULTS.md`)

- **Question:** does starting from the query (instead of a trained vector per
  node) close the gap, on the team's ~115-candidate lists? Do name vectors help?
- **Pre-declared:** yes. Descriptive; no decision rule.
- **Result (3 seeds):** the earlier R-GCN restricted to the team's list 19.01%
  (the list alone: +11.3); query-first `qf` 39.54% [36.43, 42.91] (+20.5
  [+16.9, +24.6] over the list-restricted R-GCN; − MOTIF alone −4.1 [−5.3,
  −3.0]). SapBERT protein names: −4.9 [−7.1, −2.6]; shuffled names −2.5
  [−3.2, −1.7]; names vs shuffled −2.5 [−4.5, −0.5].
- **Verdict:** starting from the query is the decisive change; names inside the
  network hurt.

### 4. One pass per seed (`PS_PLAN.md`)

- **Pre-declared:** yes. **Stopped** after fold 4 (folds 0 to 3 ran out of memory
  two at a time) by the user's decision, citing the team's records (decoy
  ceiling 1.72 points; five-pass MOTIF +0.41 to +0.56, intervals including
  zero). **Not scored.**

### 5. Steps A and B (`NEXT_PLAN.md`, `STEP_AB_RESULTS.md`)

- **Pre-declared:** yes, including the rule "build step C only if round-1
  precision@5 ≥ 0.60".
- **Result:** `qf` precision@5 on inner slices 0.541 → **step C not built by the
  rule.** Three-seed rank average +0.24 [+0.14, +0.35]. Summed messages
  (`qf_sum`) 42.69% [39.25, 46.32], +3.15 [+2.41, +4.03] over `qf`; 40 epochs
  (`qf_40`, averaged messages) +0.81 [+0.59, +1.03].
- **Verdict:** summing messages is the second large gain.

### 6. Phenotypes, and step C (`C_PLAN.md`, `C_RESULTS.md`)

- **Pre-declared:** the plan was written before training, but **step C's
  go-ahead was the user's decision after `qf` failed the 0.60 rule**; C0 then
  showed `qf_sum` clearing it on the inner slices (precision@5 0.625). The
  phenotype graph rules (hub cap 50, two-protein rule) and the cut to seed 11
  were amendments made after measuring graph sizes, before training.
- **Result:** phenotypes − `qf_sum` (seed 11) −0.17 [−0.49, +0.15]; with SapBERT
  phenotype names −2.09 [−2.75, −1.43]. Denoising model, three rounds: round 3 −
  round 1 −3.00 [−3.74, −2.30]; round-2 picks only 42% correct.
- **Verdict:** neither helps.
- **Deviations:** step C's smoke test read two of fold 0's held-out queries; its
  training was restarted once (thread contention), with no result from the
  first start.

### 7. Overlap with the team's system (`OVERLAP_PLAN.md`, `OVERLAP_RESULTS.md`)

- **Amendment 1 (pre-declared):** does `qf_sum` find members the system misses?
  Checks passed (system scores reproduced every recorded hit count). Union
  recall (`qf_sum` ∪ system) − (system ∪ system): +1.46 [+1.07, +1.87] → the
  rule said **build the combiner**.
- **Amendment 2 (pre-declared):** a third, text-based model: (`qf_text` third
  list) − control +1.58 [+1.28, +1.85] → the rule said **include `qf_text`**.
  Names vs shuffled names +0.05 [−0.21, +0.32].
- **Post hoc (after amendment 2):** random-list controls; fixed equal-weight rank
  averages (system + `qf_sum` −0.62 [−0.95, −0.31]). The random-list reading,
  "no better than random", was **wrong**: it was confounded by list size and is
  corrected in amendment 3.
- **Amendment 3 (post hoc, the user's request):** per pick, `qf_sum`'s new picks
  are members 17.9% of the time, three times random (6.0%) but below the
  system's next ranks (21.3%): −3.3 [−4.7, −2.1]. Learned combiner (team's P25
  recipe, single-level cross-fitting): system + `qf_sum` +0.04 [−0.06, +0.15];
  + SapBERT +0.78 [+0.43, +1.13].
- **Verdict:** the union "go" signals of amendments 1 and 2 did not translate
  into a usable gain; the nested combiner runs were not done.

### 8. What the name signal is (`NAMES_PLAN.md`, `NAMES_RESULTS.md`)

- **Pre-declared:** yes (after the user confirmed names are allowed).
- **Result (~115 lists):** a gene-symbol prefix rule reproduces 68% [42%, 91%]
  of SapBERT's combiner gain (prefix arm +0.53 [+0.22, +0.85]); SapBERT adds
  +0.25 [+0.06, +0.44] beyond it. Placeholder-named proteins are 0.05% of hidden
  members; none of SapBERT's new hits.
- **Deviation:** 5 of 35,808 combiner rows differ from amendment 3 by one hit
  (1 vs 2 CPU threads flipping near-ties); means differ by under 0.001 point.

### 9. `qf_sum` at 40 epochs (`QF40_PLAN.md`, `QF40_RESULTS.md`)

- **Pre-declared:** yes, with the equivalence rule (parity only if the 95%
  interval of the difference lies within ±1.0).
- **Result:** 43.77% [40.22, 47.52]; − MOTIF alone **+0.11 [−0.38, +0.61]**; −
  `qf_sum` +1.08 [+0.78, +1.38].
- **Verdict:** **parity with fine-tuned MOTIF alone**, without pretraining.

### 10. Full-system parity (`PARITY_PLAN.md`, `PARITY_RESULTS.md`)

- **Part 1, original:** stopped at its gate (MOTIF-alone per-candidate scores
  are not saved, so MOTIF + rules could not be rebuilt).
- **Part 1, amendment 1 (pre-declared; written after part 2's result):** gate
  passed: the team's rules-only combiner reproduced exactly (0 of 8,952 hit
  counts differ). `qf_sum_40` + rules 44.76% vs recorded MOTIF + rules 44.65%:
  **+0.11 [−0.30, +0.48] → parity.** Clean input −0.38 [−0.73, −0.04] (within
  ±1.0; a small deficit likely).
- **Part 2 (pre-declared):** system + `qf_sum_40` through the combiner +0.26
  [+0.13, +0.39].
- **Asymmetry:** A's training-query scores are single-level out of fold; B is
  fully nested (P26: nesting moved P25's fusion gain from +0.85 to +0.89).

### 11. Screening extra combiner inputs (`SCREEN_PLAN.md`, `SCREEN_RESULTS.md`)

- **Pre-declared:** yes, with the entry rule (new picks must beat the system's
  next ranks with the 95% lower end above zero).
- **Result:** no variant passes; the best, `qf_sum_40`, −2.01 [−3.02, −0.99] per
  pick; leave-one-input-out variants −2.5 to −3.0.
- **Verdict:** no combiner arm; evidence-specific models proposed, not run.

### 12. Names on the team's 256-candidate lists (`NAMES256_PLAN.md`, `NAMES256_RESULTS.md`)

- **Pre-declared:** yes, with the team's rule (adopt at ≥ +1.0 with the 95%
  lower end above zero; "positive, below the team's threshold" if above zero but
  under 1.0). **Outside-graph information** (gene-symbol names).
- **Gate:** passed: P31's system B reproduced exactly (0 of 17,904 hit counts
  differ; 46.14% hard, 49.75% clean).
- **Result:** system + SapBERT + prefix 47.07%; − system **+0.93 [+0.48, +1.41]**
  (nominal 98% [+0.40, +1.49]); clean +0.80 [+0.32, +1.33]. Prefix adds nothing
  beyond SapBERT here (−0.02 [−0.09, +0.05]); `qf_sum_40` adds nothing on hard
  input (−0.00 [−0.09, +0.09]), scored outside its training conditions.
- **Verdict:** **positive, below the team's threshold**; no loss on clean input.
- **Correction (6 December 2026):** these combiners were fitted on every query
  repeated 4 times (`AUDIT_DUPLICATES.md`). Refitted on one copy of each query:
  B − system **+0.85 [+0.37, +1.36]**, clean +0.77 [+0.25, +1.32]; the verdict is
  unchanged (positive, below the team's threshold). Corrected values beside the
  originals in `NAMES256_RESULTS.md`.
- **Deviation:** the run was relaunched once as a detached process (background
  jobs here stop after 30 minutes); the gate result was identical.

### 13. Phase 0: learning curve, where the misses are, GPU probe (`PHASE0_PLAN.md`, `PHASE0_RESULTS.md`)

- **Split roles fixed here for every later phase:** inner validation slices for
  diagnostics and tuning; cross-fitted held-out folds only for the gated
  comparison; development and reserved pathways untouched.
- **Learning curve (pre-declared, with the rule "data-limited if 100% beats 75%
  by ≥ +0.5 with the 95% lower end above zero"; inner slices, half B):**
  `qf_sum` at 40 epochs on 25 / 50 / 75 / 100% of the training pathways (whole
  overlap groups, 3 draws, 5 folds): 41.60, 42.79, 43.69, 44.02%.
  - **100% − 75% +0.33 [−0.04, +0.65] → not data-limited, so Phase 3 went before
    Phase 2.**
  - Per-step gains +1.18, +0.90, +0.33; +1.28 points per doubling of training
    pathways.
  - About half the runs kept epoch 38–40 at every size.
- **Where the misses are (pre-declared, descriptive; `qf_sum_40`, inner slices,
  optimistic):** of hidden-member occurrences, 38.2% recovered, 11.6% at ranks
  21–40, 8.2% at 41+, **41.9% not on the ~115 list**.
- **Post hoc (labelled):**
  - **Gains available:** with perfect ordering of the existing lists, mean
    Recall@20 would rise from 47.2% to 60.3%. Listing every member as well would
    take it to 85.1%, the most Recall@20 allows.
  - **Where the list loses most:** small pathways. Above 40 hidden members the
    20-slot cap dominates.
- **GPU timing probe (in the plan as a measurement, no rule; `colab_probe.py`,
  run by the user on a Colab NVIDIA L4, 22.03 GiB, torch 2.14.1 with CUDA 13.0):**
  - **Source: the console record, not the results file.** The figures below are
    from `probe/probe_out/probe_console_L4.txt`, the console output the user
    pasted on 6 December. The probe's results file (`probe_results.json`)
    stayed on the user's Google Drive and was not read.

    | Measurement | Seconds per step | Peak memory |
    |---|---|---|
    | a. Local query graphs, batch 32 (mean 507 nodes per graph; 50 timed steps) | 0.053 (sd 0.001) | 513 MB |
    | b. Whole graph (15,727 nodes, 822,504 edges), width 64, batch 4 (3 timed steps) | 0.167 | 5.8 GB |
    | b. Whole graph, width 128, batch 4 (3 timed steps) | 0.365 | 11.5 GB |
    | b. Whole graph, batch 16, width 64 or 128 | out of memory | — |

  - **The probe's own projections** (2,000 queries per epoch, 40 epochs, 5 folds
    × 3 seeds): Phase 3 0.56 h with local graphs, 13.9 h whole-graph at width 64,
    30.4 h at width 128. Phase 2 (100,000 sets, one epoch): 0.05, 1.16 and
    2.53 h.
  - **A note at the end of the console file** says the `qf` recipe passes over
    about 500 queries per epoch, not 2,000, so the Phase 3 projection is about
    4× too high for it (about 7 h for width 64 at 80 epochs). Both parts check
    out here:
    - the `qf` runs' manifests hold 1,820 to 2,080 training rows per fold over
      4 draws, with one draw per epoch;
    - 125 steps × 0.167 s × 80 epochs × 15 runs ≈ 7.0 h.
  - **The whole-graph times rest on 3 timed steps each**, so they are rough.
  - **Measured for comparison:** Phase 3a's 45 local-graph runs on the same GPU
    type took 1.3 to 3.6 minutes each (experiment 15).

### 14. Phase 1: four one-change arms against `qf_sum_40` (`PHASE1_PLAN.md`, `PHASE1_RESULTS.md`)

- **Pre-declared:** yes.
  - **Rule:** keep an arm if it gains ≥ +0.5 on hard input with the 95% lower
    end above zero, with the clean safeguard; combine every kept change.
  - **Runs:** 3 seeds × 5 folds per arm, CPU.
- **Result (hard; − reference 43.77%):**

  | Arm | Difference [95%] |
  |---|---|
  | 80 epochs | +0.22 [+0.02, +0.41] |
  | Width 128 | +0.21 [+0.01, +0.39] |
  | Listwise loss | −0.09 [−0.29, +0.10] |
  | 256-candidate lists | −0.32 [−0.73, +0.03] |
  | 512-candidate lists | −0.78 [−1.35, −0.28] |

  The longer lists raise the perfect-ordering ceiling (57.5 → 63.7 → 67.5% on
  held-out hard input), but recall falls.
- **Verdict:** **none kept**, so there was no combined run, and the Phase 1
  model is `qf_sum_40`.
- **Deviation:** the first 512-list attempts were killed for memory (none had
  written a result). They were rerun one at a time, as the plan provided.

### 15. Phase 3a: the rule prior on long lists (`PHASE3A_PLAN.md`, `PHASE3A_RESULTS.md`, `out/phase3a/phase3a_report_colab.json`)

- **The model:** score = the team's rrf rule score plus a `qf_sum` correction
  that starts at zero. 45 runs (3 arms × 5 folds × 3 seeds) on the user's Colab
  NVIDIA L4.
- **Source:** the full report file, brought back 7 December
  (`out/phase3a/phase3a_report_colab.json`).
  - **Code:** every run carries the packaged `phase3a.py`'s hash (565ac00a5d07).
  - **The report's own checks held:** 2,984 hard and 2,984 clean queries per
    arm and seed, matched one to one with the reference's.
  - **Not here:** the per-query rows and the row-hash counts (`rows_fold*.json`)
    stayed on the user's Google Drive. The build stops if more than 0.1% of a
    list's rows in a fold differ from the cached rows, so none did, but the
    counts themselves are not recorded.
- **Pre-declared, with the rule:** `res512` must gain ≥ +0.5 over `qf_sum_40` +
  rules through the team's combiner (~115 lists, 44.76% hard, 48.28% clean), with
  the 95% lower end above zero and the clean safeguard.
- **Result:**
  - hard **−0.67 [−1.21, −0.12]** (nominal 98% [−1.33, −0.03]);
  - clean −0.48 [−1.06, +0.09], so the clean safeguard held, but the hard part
    failed.
  - **The rule fails; whole-graph scoring (Phase 3b) is off.** The reference
    carries the fold-leak caveat; the residual model does not.
- **In the plan as descriptive (not gated):**
  - **The other arms against the reference:**
    - `res115` −0.57 [−1.07, −0.13] hard, −0.52 [−0.94, −0.14] clean;
    - `res256` −0.44 [−0.84, −0.02] hard, −0.27 [−0.73, +0.19] clean.
  - **Levels and shares of the ceiling, per list** (held-out queries; coverage
    and ceiling as query means, in %; share = mean recall ÷ mean ceiling, with
    the group bootstrap applied to the ratio):

    | List | Input | Coverage | Ceiling | Rules alone | Residual model [95%] | Residual share of ceiling [95%] | Rules' share of ceiling [95%] |
    |---|---|---|---|---|---|---|---|
    | ~115 | hard | 63.3 | 57.5 | 35.12 | 44.19 [40.81, 47.77] | 76.9 [74.9, 78.9] | 61.1 [57.8, 64.1] |
    | 256 | hard | 72.9 | 63.7 | 35.12 | 44.32 [40.84, 48.00] | 69.6 [67.0, 72.0] | 55.2 [52.3, 57.8] |
    | 512 | hard | 79.4 | 67.5 | 35.12 | 44.10 [40.53, 47.88] | 65.3 [62.3, 68.0] | 52.0 [49.2, 54.6] |
    | ~115 | clean | 67.6 | 60.6 | 37.78 | 47.76 [44.02, 51.54] | 78.8 [76.9, 80.8] | 62.4 [59.4, 65.1] |
    | 256 | clean | 76.8 | 66.2 | 37.77 | 48.01 [44.25, 51.86] | 72.5 [70.1, 74.8] | 57.1 [54.4, 59.6] |
    | 512 | clean | 82.6 | 69.5 | 37.77 | 47.80 [44.07, 51.61] | 68.8 [65.9, 71.3] | 54.3 [51.6, 56.8] |

    - **The rules alone** (each run's epoch-0 state) score within 0.01 point
      of each other on every list: hard 35.12% [30.99, 39.14], clean 37.77%
      [33.56, 41.79] (the 256 and 512 lists' intervals).
    - **The residual model** sits about 9 points above them on hard input and
      about 10 on clean, on every list. These are differences of the reported
      levels; no interval was computed for them.
  - **Cascade check** (no bar fixed in the plan): coverage of hidden members in
    the model's top K of the 512 list, minus the rules' own list of the same
    length:

    | K | Hard [95%] | Clean [95%] |
    |---|---|---|
    | The query's own ~115-list length (mean 114.8 hard, 113.8 clean) | +6.41 [+5.36, +7.52] | +6.27 [+5.30, +7.36] |
    | 115 | **+6.46 [+5.51, +7.51]** | +6.45 [+5.50, +7.53] |
    | 256 (against the rules' 256 list) | +3.86 [+3.27, +4.54] | +3.60 [+3.14, +4.16] |

    On the K = 115 result, the user planned the cascade (experiment 19).
  - **Kept epochs** (inner slices, best of 1 to 80):
    - `res512` 58 to 80 (median 72); `res256` 41 to 80 (median 67); `res115`
      44 to 79 (median 66);
    - 22 of the 45 runs kept epoch 70 or later;
    - in every run the kept epoch beat the rules' own slice value (epoch 0) by
      +7.5 to +17.0 points.
  - **Run time** (each run's manifest): `res115` 1.3 to 1.5 minutes, `res256`
    1.7 to 2.1, `res512` 2.9 to 3.6; about 1.7 GPU hours for all 45 runs.

### 16. Systematic screens: GO complexes and mined rules (`SYSTEMATIC_PLAN.md`, `SYSTEMATIC_RESULTS.md`)

- **Pre-declared:** yes.
  - **Gate:** a score's novel picks (top 20, not in the system's top 20) must
    beat the system's ranks 21 to 20+k with the 95% lower end above zero.
  - **Picks:** firing picks only, the user's choice made before any held-out
    result.
  - **Amendment 1 (before any result):** removed duplicated queries from the
    input cache.
- **Result (hard, against P31 system B on the 256 lists):**
  - **GO-complex completion** (outside the team's graph; near-copy guard):
    **−6.20 [−9.57, −2.85]**. It fired in 24% of query-seeds; its picks were
    members 36%, against 42% for the system's next ranks.
  - **Mined rules** (learned out of fold): **−12.19 [−17.25, −7.20]**.
  - Both beat random picks.
- **Verdict:** neither passes; no combiner arm.
- **Descriptive:** the 29 rules kept in every fold are mostly "interacts with ≥2–3
  inputs" and "shares a training pathway with ≥3 inputs", close to the team's
  walk and vote rules.
- **Deviations:** before the plan, the hierarchy direction was checked on HPO,
  the complex sets were built, and the firing rate was counted on 400 fold-0
  training queries (no held-out query). CORUM could not be downloaded and was not
  used.

### 17. Duplicate-query audit and the names correction (`AUDIT_DUPLICATES.md`, `NAMES256_RESULTS.md`)

- **A correction, not a new test:** the names test on the 256 lists (experiment
  12) had fitted its combiners on every held-out query **4 times**.
- **Audit:** every other combiner result was checked (amendment 3, parity parts 1
  and 2, the ~115 names arms, the systematic screen). None had duplicates, and no
  other reported number changes.
- **Corrected (hard):**
  - B − system **+0.85 [+0.37, +1.36]** (recorded +0.93);
  - A (SapBERT) +0.90 [+0.40, +1.41];
  - C +0.89 [+0.38, +1.41].
- **Verdict re-read by the same rule:** unchanged, positive, below the team's
  threshold.
- **Guard:** every combiner fit now goes through `combiner_guard.py`, which
  refuses repeated (query, seed).

### 18. Phase 4: DepMap co-essentiality and co-expression (`PHASE4_PLAN.md`, `PHASE4_RESULTS.md`)

- **Pre-declared:** yes, with the same per-pick gate as experiment 16 ("has data"
  picks). The data are **outside the graph**:
  - **Files:** CRISPRGeneEffect and expression, release "26Q3" as stated by the
    user and not verifiable from the files.
  - **Coverage:** 10,569 / 10,783 / 10,559 of the 10,849 proteins.
- **Result (hard):** co-essentiality **−9.25 [−13.37, −6.27]**; co-expression
  **−10.83 [−14.94, −7.27]** against the system's next ranks. Both beat random.
- **Verdict:** neither passes; no combiner, no realism split, no Phase 3c input.
- **Open point:** the expression file's name is DepMap's pre-2025 naming. The
  user was asked to confirm the release.

### 19. Phase 3c: the cascade (`PHASE3C_PLAN.md`), planned, stopped before any result

- **Plan (pre-declared):**
  - **Stage 1:** 3a's residual model, nested over the team's 15 held-out sets,
    gives each query a top-115 list (Colab).
  - **Stage 2:** the team's system rebuilt here, with MOTIF never trained on
    stage-1 lists and the stage-1 lists swapped in at scoring. The gate was to
    reproduce 45.68% per query exactly.
  - **Rule:** ≥ +0.5 over the 256-list system (46.14%).
- **Stopped by the user's decision before any result:**
  - **Stage 1:** no stage-1 output was brought back or read. Whether any stage-1
    runs finished on Colab is not known here.
  - **Stage 2:** the gate rebuild was started and then stopped after 6 of 15
    held-out sets. `extend` and `evaluate` never ran, so no hit count was
    compared.
  - **Arms:** no arm ran.

---

## Deviations, all in one place

- **Decisions taken with results visible:** step C's go-ahead after the 0.60
  rule failed (later cleared by `qf_sum`, C0); the phenotype graph rules and
  seed cut; every overlap amendment (each written before its own figures, after
  earlier ones); amendment 3 and the post-hoc checks before it; the parity
  amendment, written after part 2's result.
- **Held-out queries read before scoring:** 8 of fold 0's held-out pathways
  (and 3 of them in the deletion smoke test) in experiment 1; 2 held-out queries
  in step C's smoke test. Nothing was changed after either.
- **Thread count:** amendment 3 used 2 CPU threads and the names analysis 1; 5
  of 35,808 combiner rows differ by one hit. Every later run fixed 2 threads,
  except the parity gate, which used the team's 1 thread to reproduce their runs.
- **Restarts and stops:** step C's training restarted once (no result from the
  first start); one pass per seed stopped after fold 4, unscored; the 256-list
  names run relaunched once as a detached process (identical gate result).
- **A correction:** the post-hoc random-list conclusion in `OVERLAP_RESULTS.md`
  was wrong (list-size confound), as recorded in amendment 3.
- **A second correction:** the names test on the 256 lists fitted its combiners
  on duplicated queries (each 4 times). It was refitted correctly: +0.93 → +0.85,
  verdict unchanged (experiment 17).
- **Memory restarts:** Phase 1's first 512-list attempts were killed for memory
  before writing anything, and were rerun one at a time as planned.
- **Before a plan, with no held-out data:** the systematic screens' hierarchy
  check, complex construction and firing count on fold-0 training queries.
  Phase 0's miss decomposition was added post hoc from saved rows.
- **Runs outside this workspace:** Phase 3a and the GPU probe ran on the user's
  Colab.
  - Phase 3a is recorded from its full report file, and the probe from its
    console record, both brought back on 7 December.
  - Phase 3a's per-query rows and row-hash counts, and the probe's results file,
    stayed on the user's Google Drive and were not read.
- **Stopped work:** Phase 3c was stopped by the user before any result. Its gate
  rebuild was partly run (6 of 15 held-out sets cross-fitted, no evaluation), and
  no stage-1 output was read.
- **Unverified label:** the DepMap release ("26Q3") is the user's statement. The
  expression file's name suggests older naming.

## What the evidence supports

**Supported (each from a pre-declared plan and rule, on training pathways
with cross-fitting):**

1. **A query-conditioned R-GCN trained from scratch matches fine-tuned,
   pretrained MOTIF on this task.** Alone: 43.77% vs 43.66%, +0.11
   [−0.38, +0.61]. Inside the team's rules combiner: 44.76% vs 44.65%, +0.11
   [−0.30, +0.48]. Both meet the ±1.0 equivalence rule fixed in advance. The
   combiner comparison carries the single-level-vs-nested asymmetry; on clean
   input it is slightly lower (−0.38 [−0.73, −0.04]).
2. **How the model reads the query is what matters most.** On identical lists,
   starting from the query adds +20.5 over a trained vector per node; summing
   messages adds +3.2; 40 epochs instead of 20 adds +1.1. The candidate list
   alone accounts for +11.3 of the original 36-point gap.
3. **The query-first model adds little to the team's system:** +0.26
   [+0.13, +0.39] through the team's combiner (40-epoch model), below the team's
   1-point bar. Every variant's new picks are about three times as accurate as
   random but below the system's own next-ranked candidates (screen: all fail).
4. **Several ideas lower recall:** feeding top picks back in (−3.0 by round 3);
   name vectors inside the network (−4.9 for proteins, −2.1 for phenotypes;
   shuffled names alone −2.5). Phenotype nodes add nothing measurable (−0.17
   [−0.49, +0.15], seed 11 only).
5. **Gene-symbol names, added as a separate score, give a small positive gain
   on the team's best system:** +0.85 [+0.37, +1.36] on the 256 lists (corrected
   6 December 2026 from +0.93, which was fitted on duplicated queries), below the
   team's threshold, with no clean-input loss. This uses information from
   outside the graph, and about two-thirds of the signal is symbol-prefix
   family naming (on the ~115 lists).
6. **For the original R-GCN, the evidence its answers cite is what they depend
   on:** deleting the three cited records removes 67.8% of correct answers,
   against 0.6% for comparable records (rebuilt protocol).
7. **The query-first model is not data-limited by the rule fixed in advance:**
   going from 75% to 100% of the training pathways adds +0.33 [−0.04, +0.65]
   (inner slices). Gains shrink with each doubling.
8. **Simple changes to the query-first model do not reach the +0.5 bar:**
   - 80 epochs (+0.22 [+0.02, +0.41]) and width 128 (+0.21 [+0.01, +0.39])
     give small real gains;
   - a listwise loss changes nothing (−0.09);
   - longer candidate lists lower recall (256: −0.32; 512: −0.78 [−1.35,
     −0.28]) even though they hold more of the answers.
9. **A rule prior does not rescue the long lists:** score = rules + learned
   correction on the 512 lists is −0.67 [−1.21, −0.12] against `qf_sum_40` +
   rules through the team's combiner (clean −0.48 [−1.06, +0.09]; the reference
   carries the fold-leak caveat).
10. **None of four further signals adds beyond the system's own next ranks,**
    though each picks members two to six times as often as random picks:
    - GO-complex completion −6.20 [−9.57, −2.85];
    - mined graph rules −12.19 [−17.25, −7.20];
    - DepMap co-essentiality −9.25 [−13.37, −6.27];
    - DepMap co-expression −10.83 [−14.94, −7.27].

**Descriptive findings (no rule; they inform but do not test):**

- **Misses:** on the inner slices, about 42% of hidden-member occurrences are
  not on the team's ~115 list. Perfect ordering of the existing lists would give
  60.3% instead of 47.2% (the decomposition is post hoc).
- **Ceilings:** with perfect ordering, held-out hard ceilings are 57.5% (~115),
  63.7% (256) and 67.5% (512). The systems reach well under these.
- **Shares of the ceiling (Phase 3a):** the residual model's hard recall stays
  at 44.1 to 44.3% on all three lists while the ceiling rises. Its share of the
  ceiling therefore falls:
  - residual model: 76.9% (~115), 69.6% (256), 65.3% (512);
  - rules alone: 61.1%, 55.2%, 52.0%.

  The extra answers the longer lists hold mostly do not reach the top 20.
- **Phase 3a's other arms:** the residual model is below the reference on every
  list. Hard: `res115` −0.57 [−1.07, −0.13], `res256` −0.44 [−0.84, −0.02].
- **Shortlist coverage:** the residual model's top 115 of the 512 list covers
  hidden members +6.46 [+5.51, +7.51] points better than the rules' ~115 list
  (Phase 3a):
  - +6.41 [+5.36, +7.52] at each query's own list length;
  - +3.86 [+3.27, +4.54] at 256;
  - about the same on clean input.

  It selects better than it ranks.
- **GPU timings (console record, not the results file):** on a Colab L4:
  - local-graph training at batch 32 takes 0.053 s per step (513 MB peak);
  - whole-graph training at batch 4 takes 0.167 s per step at width 64 and
    0.365 s at width 128, with peaks of 5.8 and 11.5 GB;
  - batch 16 runs out of memory at both widths.

  Phase 3a's real runs took 1.3 to 3.6 minutes each.

**Not supported:**

- That any model here **beats** MOTIF or the team's system without outside
  information: parity is the claim, not superiority.
- That combining the query-first model with the team's system is **worthwhile**:
  the union "go" signals (+1.46, +1.58) did not become a usable gain; the nested
  combiner was never built.
- Anything about **development or reserved pathways**: none was scored. All
  results are development evidence on training pathways, not confirmation.
- That names help with **poorly characterised proteins**: such proteins are 0.05%
  of hidden members here.
- That the deletion-test result holds for the **query-first model**: it was run
  only on the original R-GCN.
- That **evidence-specific models** would help: proposed, not run.
- That a **learned shortlist (the cascade) improves the team's system**:
  Phase 3c was stopped before any result.
- That **whole-graph scoring** or **pretraining on more data** would help:
  Phases 3b and 2 were not run. The learning curve argues against data being
  the limit.
- **Firm whole-graph run times:**
  - the whole-graph step times rest on 3 timed steps each, taken from the
    console record rather than the results file;
  - the probe's own projections assume 2,000 queries per epoch, about 4× the
    `qf` recipe's;
  - whole-graph training was never run.
- That GO complexes, mined rules or DepMap profiles **carry no information**:
  they beat random picks. They fail only against the system's next ranks, and
  were never tested as combiner inputs.
- That one **list length suits the residual model best**: each of its three arms
  was compared only with the reference, never with the others (hard 44.19,
  44.32, 44.10%).
- That the DepMap files are **release 26Q3**: stated by the user, not verified.
- **Post-hoc results** (the random-list controls, fixed rank averages, amendment
  3's per-pick figures and its combiner +0.78, Phase 0's miss decomposition)
  inform interpretation but are not pre-declared tests; the random-list
  conclusion was wrong and is corrected.
