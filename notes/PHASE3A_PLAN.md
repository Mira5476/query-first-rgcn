# Phase 3a: the rule prior on long local lists. Plan, fixed before computing

Written 6 December 2026, 02:45, at the user's request. Every earlier result was visible when it was written (`SUMMARY.md`, `PHASE0_RESULTS.md`, `PHASE1_RESULTS.md`).

- **Who runs what:** the user runs Phase 3a on a Colab GPU with `phase3a.py`. It was tested here on CPU for a few steps only, with no held-out query read.
- **Where results go:** `PHASE3A_RESULTS.md`.

## Split roles (as before)

- **Inner validation slices:** pick each run's kept epoch, and serve diagnostics only.
- **Cross-fitted held-out folds:** used only for the gated comparison and for the descriptive reports below.
- **The 134 development and 125 reserved pathways:** untouched.

## Model: rule score plus a learned correction

- **Score:** each candidate's score is its **rule score** plus a **learned correction**.
- **Rule score:**
  - the team's reciprocal-rank fusion from `retrieve()`, rrf = 1/(61 + vote rank) + 1/(61 + walk rank), under the strict mask;
  - **standardised within each query** over that query's visible list candidates (mean and population standard deviation);
  - stored in the rows.
- **Correction:**
  - `qf_sum`'s network: summed-message R-GCN, 6 layers, width 64, residual and LayerNorm, MLP head, started from the query node over the local graph;
  - initial weights are `qf_sum`'s at the same seed, except that **the head's last layer (weight and bias) starts at zero**. The correction is then exactly 0, so training starts exactly at the rules' ordering.
- **Training:**
  - pairwise softplus loss on the final score;
  - batches of 32 queries; AdamW with learning rate 0.001 and weight decay 0.0001; clipping 1.0; hard input;
  - draws 20 to 23 cycled;
  - **80 epochs, with the best inner-slice epoch among 1 to 80 kept** (earliest on a tie). The slice value at epoch 0, which is the rules alone, is recorded too.
  - The 80 epochs are a budget choice carried over from Phases 0 and 1, not a tested gain.
- **Batch order:** seed [seed, fold, 5], as before.

## Arms

`res115`, `res256` and `res512` are the residual model on the team's ~115 union list, on the `wide_pool` list cut at 256, and on the same list cut at 512.

- **Rows:** the same lists and local graphs as Phase 1, rebuilt from the team's code. Each rebuilt row is checked against hashes of the rows cached here (see Mechanics).
- **Runs:** 3 seeds (11, 17, 31) × 5 folds per arm, one run at a time.

## Reference

**`qf_sum_40` + rules through the team's combiner, on the ~115 lists: 44.76% hard, 48.28% clean.** Its per-query rows are in `out/parity/arm_a_rows.csv`, seeds 11, 17 and 31.

**Fold-leak caveat:**
- **The reference carries it.** Its combiner was fitted on training-query `qf_sum_40` scores that each came from that query's own fold model. Those models were trained on folds that include the evaluation fold, so information from the evaluated fold reaches the combiner's training inputs. In the team's P26 check, full nesting moved the comparable fusion gain only from +0.85 to +0.89, but it has not been measured for this reference.
- **The residual model does not.** Each fold's model is trained only on that fold's training pathways, its epoch is chosen on that fold's inner slice, and the rule score comes from fixed rules under the strict mask.

## Gated comparison (primary)

- **Contrast:** **`res512` − reference**, on the 2,984 held-out hard queries.
- **Pairing:** by query (fold, condition, pathway, draw). Each value is the query's Recall@20, averaged over the 3 seeds.
- **Interval:** the team's group bootstrap, with 5,000 resamples over overlap groups and seed 20261119. 95% intervals are reported, plus nominal 98%.
- **Rule, fixed now.** **Pass** if:
  - the hard difference is **at least +0.5 points**, with its **95% lower end above zero**;
  - **and** the **clean safeguard** holds: the clean difference's 95% upper end is not below zero.
- **If it passes:** whole-graph scoring (Phase 3b) is next, and the user runs the Colab timing probe.
- **If it doesn't:** stop and report.

## Also reported (descriptive, not gated)

- **The other two arms:** `res115` − reference and `res256` − reference, hard and clean, with the same intervals.
- **The rules alone:** Recall@20 of the rrf ordering on each list, which is each arm's epoch-0 state.
- **Per list (~115, 256, 512), on held-out hard and clean queries:**
  - **coverage**, the share of hidden members on the list (query mean);
  - **the perfect-ordering ceiling**, the query mean of min(20, listed hidden members) / hidden members;
  - **Recall@20** of the residual model and of the rules alone;
  - **recall as a share of the ceiling**, as mean recall ÷ mean ceiling, with a group-bootstrap interval (the same resampling, applied to the ratio of sums).
- **Cascade check (free, from the 512-list runs).** Coverage of hidden members in the residual model's top K of the 512 list (mean over seeds, ties broken by the team's key), for:
  - **K = that query's own ~115-list length**, the matched comparison, because the union list varies from 75 to 128 candidates;
  - **K = 115** exactly;
  - **K = 256**.

  Each is compared with the rules' own lists: ~115 (63.4% hard) and 256 (72.9% hard). The paired differences get the team's group bootstrap. This is descriptive: it informs whether a cascade (a learned 115-list fed to the team's system) gets planned next, and no rule is fixed for it.
- **Kept epoch for every run**, plus each run's epoch-0 slice value, wall time and device.

## Checks

- **Here, before handing over (CPU, few steps, no held-out query):**
  - the model's initial weights before zeroing equal `qf2.make_model("qf_sum", seed)`'s for seeds 11, 17 and 31, with identical outputs on a batch;
  - after zeroing, the scores equal the rule score exactly;
  - the fold split equals `qf.fold_parts`;
  - the rule score equals rrf recomputed from `retrieve()` and standardised;
  - the bootstrap function equals the one used in earlier phases;
  - an interrupted run resumes, and a finished run is skipped.
- **On Colab:**
  - every rebuilt row's hash (graph, list, visibility, targets) is compared with the rows cached here, and differing rows are counted and reported. A list-and-fold with more than 0.1% differing rows stops the build;
  - every arm covers exactly the reference's 2,984 hard and 2,984 clean queries;
  - all runs carry one code hash;
  - checkpoint hashes are verified before scoring.

## Mechanics

- **Paths:** all relative to `pathway_task/`.
- **Team code:** `TEAM_ROOT` defaults to `pathway_task/probe`, which holds the team's `config.py`, `data.py`, `retrieval.py` and `data/edges.npz`, unchanged. It can be set with `--team-root` or `PATHWAY_TEAM_ROOT`, and the files' SHA-256 hashes are checked.
- **Device:** `--device` defaults to cuda if available, else cpu.
- **Resume:** each run saves its full state after every epoch and resumes from it after a disconnect. A run with a finished manifest is skipped, as is a score file that already exists.
- **Reproducibility:** GPU scatter-adds are not bitwise deterministic. The seeds fix the initial weights and batch order, not the last bits.
