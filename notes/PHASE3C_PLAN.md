# Phase 3c: the cascade. Plan, fixed before computing

Written 7 December 2026, 03:20, at the user's request. Every earlier result was visible when it was written, including the Phase 3a outcome (`PHASE3A_RESULTS.md`): the rule failed (−0.67 [−1.21, −0.12]), and the top-115 cascade check was +6.46 [+5.51, +7.51].

- **Stage 1** runs on the user's Colab GPU (`phase3c_stage1.py`), tested here on CPU for a few steps only.
- **Stage 2** runs here on CPU with the team's package.
- **Results** go in `PHASE3C_RESULTS.md`.

## Split roles (as before)

- **Inner validation slices:** pick each stage-1 run's kept epoch.
- **Cross-fitted held-out folds:** used only for the gated comparison and the reports below.
- **The 134 development and 125 reserved pathways:** untouched (the team's package never reads reserved pathways, and its strict-rule pipeline does not score development pathways).

## The 15 held-out sets

The team's nesting uses **15 held-out sets**: each fold alone (5) and each pair of folds (10).
- **A single set (k):** its models score fold k's queries. These are the **test** queries, hard and clean.
- **A pair set (j, k):** its models score folds j and k's queries. These are the **inner** queries on which a scorer is fitted for outer fold k (from fold j) or outer fold j (from fold k), so neither fold is ever seen.

## Stage 1: selection (Colab GPU, `phase3c_stage1.py`)

- **Model:** Phase 3a's residual model on the rules' 512 lists, unchanged:
  - **Score:** the rule score (the team's rrf of vote and walk ranks, standardised within each query over its visible list) plus `qf_sum`'s correction, whose last head layer starts at zero.
  - **Training:** pairwise loss; batches of 32; AdamW with learning rate 0.001 and weight decay 0.0001; clipping 1.0; 80 epochs cycling draws 20 to 23; hard input. The best inner-slice epoch among 1 to 80 is kept (earliest on a tie).
- **Fully nested, for each held-out set H and seeds 11, 17 and 31 (45 runs):**
  - **Training data:** pathways whose fold is not in H, under the team's strict mask with H's membership records deleted (`masked_membership(u, H)`). The lists are the rules' 512 under that mask.
  - **Inner slice:** 15% of the remaining overlap groups, drawn with seed [42, 2, *H]; batch order seed [seed, *H, 5]. For a single set these equal Phase 3a's, so the five single-set models repeat 3a's `res512` runs, up to GPU nondeterminism.
  - **Applied to:** every query of H's folds (hard; clean as well for single sets).
- **The stage-1 list:** each query's **top 115** visible candidates of its 512 list by stage-1 score (ties by `kg.tie`), together with their stage-1 scores. Seed s's lists go with stage-2 seed s.
- **Row check:** single-set rows are compared with the hashes of the rows cached here (as in 3a). Pair-set rows have no cached counterpart, so they are counted as "not in reference".
- **Reported, descriptive:** stage-1 top-115 coverage of hidden members on the test queries (hard; mean over seeds; query mean) against the rules' ~115 list, **by hidden-member band** (5–10, 11–20, 21–40, 41–95), with paired differences and the team's group bootstrap. Also every run's kept epoch.

## Stage 2: ranking (here, CPU, the team's package)

**The team's current system, unchanged except the list.** The package is in `GroupWork/csci-5922-project/primekg-pathway-completion` (commit `dce547a9`).
- **Components:** MOTIF with layers 5–6 and the head fine-tuned; the vote and walk rules; P27a path evidence and its scorer; the P25 combiner features; strict masking; nesting.
- **Environment:** the package's own pins (`requirements.txt`: torch 2.8.0, torch-geometric 2.4.0, torch-scatter 2.1.2, numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0), single-threaded.
- **Upstream MOTIF:** `https://github.com/HxyScotthuang/MOTIF`, commit `30b2ff3c64892a14f1715b3e929855fc1abd2c81` (pinned by `setup.sh`), downloaded by hand by the user. Its released checkpoints are checked by the package's own SHA-256 test.

**MOTIF never trains on stage-1 lists** (the user's choice):
- **The nets:** MOTIF is fine-tuned exactly as in the gate's rebuild, per held-out set and seed, on rows from the rules' ~115 lists.
- **Where the stage-1 lists enter:** they replace the list **at scoring**, for every scored query: the test folds (single sets, hard and clean) and the pair-set queries the evidence scorer is fitted on (out of fold for both folds). This mirrors how the 256-list reference was built (same nets, the list swapped at scoring).
- **What changes with the list:**
  - each scored query's local graph, MOTIF score and path-evidence counts are rebuilt on its stage-1 list with the package's own functions (`build_row`, `evidence.counts`);
  - the rules' scores are read for those candidates.
- **Option 2 is not run:** refitting MOTIF on stage-1 lists would train it on lists that are in-sample for stage 1. A properly nested version is possible later, only if 3c passes.

**Gate (stop if not met):**
- **The rebuild:** the team's pipeline, rebuilt here from scratch on the rules' ~115 lists (`python -m pathway_completion all`), must reproduce the recorded 45.68% **per query exactly**. That means every one of the 8,952 hard query-seed hit counts of `motif_rules_evidence`, compared with `results/recorded/crossval_strict_rows.csv.gz`.
- **Also reported:** the package's own comparison of all 107,424 recorded rows (including the 256-list arm).
- **If it fails:** stop and report.

**Arms (nested exactly as the team's `motif_rules_evidence`):** for outer fold k and seed s, the path-evidence scorer is fitted on the inner queries (fold j's queries scored by pair set (j, k), every j ≠ k) and applied to fold k's test queries, hard and clean.
- **Primary, `cascade_stage1`:** the stage-2 system on stage-1 lists, **with the stage-1 score added as one combiner input**. Sources are MOTIF, vote, walk and stage 1, each giving the combiner's z-score and rank-fraction columns, read with the path evidence by the team's scorer.
- **Secondary, `cascade`:** the stage-2 system on stage-1 lists, unchanged (sources MOTIF, vote and walk, with path evidence).
- **Uniqueness check:** each (query, seed) appears once among a scorer's inner queries (the `combiner_guard` check).

## Reference and rule

- **Reference:** the team's system on the rules' 256 lists, **46.14% hard** (49.75% clean), per query: `motif_rules_evidence_256` in the recorded rows. It is fully nested, as the cascade is: no fold-leak caveat applies to either.
- **Unit:** the query, of which there are 2,984 hard and 2,984 clean. Its value is the mean of Recall@20 over seeds 11, 17 and 31, and differences are paired by query.
- **Interval:** the team's group bootstrap, with 5,000 resamples over overlap groups and seed 20261119. 95% and nominal 98% intervals are reported.
- **Rule, fixed now.** **Pass** if:
  - **`cascade_stage1` − reference** on hard input is **at least +0.5 with the 95% lower end above zero**;
  - and the **clean safeguard** holds: the clean difference's 95% upper end is not below zero.
- **Also reported (descriptive):**
  - both arms against the team's system on the rules' ~115 lists, **45.68%** (`motif_rules_evidence`, recorded);
  - `cascade` against the reference;
  - **recall as a share of each list's ceiling**, for the ~115, 256 and stage-1 lists. The ceiling is the query mean of min(20, listed hidden members) / hidden members, and the share is mean recall ÷ mean ceiling, with the same bootstrap on the ratio.

## Checks

- **Stage 1:** single-set rows match the cached rows; every run carries one code hash; checkpoint hashes are verified before the lists are written.
- **Stage-1 lists:** every test and inner query has a list for each seed; every list has 115 visible candidates (or all of them, if fewer); excluded proteins are never listed.
- **Stage 2:** the gate above. The stage-2 rows built on the rules' ~115 lists with the cascade's own code reproduce the gate's MOTIF scores for a sample of queries, so the only change is the list.
- **Combined:** both arms cover exactly the reference's 2,984 hard and 2,984 clean queries.

## Status (7 December 2026, 03:50): stopped by the user's decision, before any result

**Phase 3c was planned but not carried out.** The user stopped it at 03:49, before any stage-1 or stage-2 result existed. No arm was run, and nothing below was read or compared.

- **Stage 1 (Colab):**
  - `phase3c_stage1.py` was written and tested here on CPU (smoke and resume tests on training-fold queries only; `out/phase3c_tests/`).
  - **Whether any stage-1 runs finished on Colab is not known here:** no stage-1 output was copied to the Mac (there is no `out/phase3c/` folder), and **none was read**.
- **Stage 2 (here):**
  - The team's pinned environment was built (`out/phase3c_tests/stage2_env_freeze.txt`) and the hand-downloaded MOTIF code was staged (commit `30b2ff3c…`; both checkpoint hashes match `config.py`). The team's 12 software tests passed.
  - **The gate rebuild was started** at 03:21 (`python -m pathway_completion all`, on the user's instruction of 03:19). **It was stopped** at 03:49 on the user's decision, after cross-fitting 6 of the 15 held-out sets (folds 0 to 4 and the pair 0–1).
  - `extend` and `evaluate` never ran, so **no hit count was compared with the recorded rows and no gate result exists**. The partial caches remain in the cloud workspace only, unread.
  - `phase3c_stage2.py` (gate, row check, scoring, arms, self-test) was written but never run.
- **Later:** a properly nested version (MOTIF refitted on out-of-fold stage-1 lists) was to be considered only if 3c passed. It is not planned.
