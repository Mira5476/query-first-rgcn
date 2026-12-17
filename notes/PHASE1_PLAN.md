# Phase 1: plan, fixed before computing

Written 5 December 2026, 12:30, at the user's request. Every earlier result was visible when it was written (`SUMMARY.md`, `PHASE0_RESULTS.md`). Phase 1 runs on CPU. Results will go in `PHASE1_RESULTS.md`.

## Split roles (as in Phase 0)

- **Inner validation slices:** pick each run's kept epoch, and serve diagnostics only.
- **Cross-fitted held-out folds:** used only for the gated comparisons below and for the combined arm's report.
- **The 134 development and 125 reserved pathways:** untouched.

## Reference

`qf_sum_40`, which is not retrained: **43.77% hard** [40.22, 47.52], 47.54% clean. Its per-query held-out results for seeds 11, 17 and 31 are saved in `out/qf/step_b40/rows_qf_sum_40_seed*.csv`.

Its recipe:
- summed-message R-GCN, 6 layers, width 64, residual and LayerNorm, MLP head;
- pairwise softplus loss;
- batches of 32 queries; AdamW with learning rate 0.001 and weight decay 0.0001; clipping 1.0;
- 40 epochs cycling draws 20 to 23, best inner-slice epoch kept (earliest on a tie);
- the team's ~115-candidate lists and local graphs, strict rule, hard input for training;
- 1 torch thread.

## Arms

Each arm changes exactly one thing. Each runs with seeds 11, 17 and 31 on all 5 folds (15 runs), 1 torch thread per run, two runs at a time.

Unless stated, an arm keeps the reference's:
- initial weights (`qf2.make_model("qf_sum", seed)`),
- batch order (seed [seed, fold, 5]),
- optimiser,
- epoch selection on the full inner slice.

1. **`ep80`: 80 epochs** (draws 20 to 23 cycled 20 times), with the best slice epoch kept (earliest on a tie). The seed, initial weights and batch order are the reference's. So epochs 1 to 40 should repeat the reference exactly. Check: its first 40 slice values should equal the reference's recorded ones. A mismatch is disclosed, not a stop.
2. **`listwise`: listwise softmax cross-entropy**, with everything else unchanged.
   - For each query, a softmax over the scores of its visible candidates.
   - Loss = the mean, over the listed hidden members, of −log softmax at that member. Every listed member is a positive, so this is cross-entropy against a uniform target over the listed members.
   - Queries with no listed member are skipped.
   - The batch loss is the mean over queries.
3. **`list256` and `list512`: longer lists.**
   - **Ordering:** the team's `wide_pool`. Every protein except the query's six excluded ones is ranked by the better of its vote rank and its walk rank, ties by vote rank.
   - **Cuts:** at 256 (exactly `retrieval.wide_pool`) and at 512 (the same ordering, cut longer).
   - **Rows:** local graphs rebuilt with the reference's recipe (clues plus listed proteins, their function terms, and training pathways under the strict mask) for the training, slice and held-out queries, hard and clean.
   - **Training and scoring:** as the reference. The slice, scored on the same kind of list, picks the epoch.
   - **Two sub-arms, each gated on its own.**
   - **Note:** the wide list leaves out the six excluded proteins, so the replaced member is never a node of the graph. In the ~115 rows it can appear as an unscored node.
   - **Reported beside Recall@20** for each list (~115, 256, 512), on the held-out queries, hard and clean:
     - list coverage, the share of hidden members on the list (query mean);
     - the perfect-ordering ceiling, the query mean of min(20, listed hidden members) / hidden members.
   - **Storage:** rows are stored compactly, as one int32 (source, target, relation) list per row, with inverse edges rebuilt at batch time. This is needed because the ~115 rows already take 320 MB per fold and 16 GB of disk is free. Check: on sample rows, the expanded arrays are identical to the reference builder's output for the same list.
4. **`w128`: width 128** for every layer, the query vector and the head. The model is built in the same order and from the same seed at width 128, so its initial weights cannot equal the reference's. Everything else, including the learning rate, is unchanged.

## Gated comparison (held-out folds)

- **Unit:** the query, of which there are 2,984 hard and 2,984 clean. Its value is the mean of Recall@20 over the 3 seeds. Differences (arm − reference) are paired on (fold, condition, pathway, draw).
- **Interval:** the team's group bootstrap, with 5,000 resamples over overlap groups and seed 20261119. 95% intervals are reported, plus nominal 98%.
- **Rule, fixed now.** **Keep an arm** if all three hold:
  - the hard difference is **at least +0.5 points**;
  - its 95% lower end is **above zero**;
  - the **clean safeguard** holds: the clean difference's 95% upper end is not below zero. An arm that is reliably worse on clean input is not kept.
- **Multiplicity:** five gated comparisons (`ep80`, `listwise`, `list256`, `list512`, `w128`), each at 95% as set, with no multiplicity correction. The nominal 98% intervals are shown alongside.

## Combined arm (the Phase 1 model, starting point for Phase 3)

- **Contents:** every kept change at once. If both list lengths are kept, the one with the larger hard gain is used (256 on a tie).
- **No arm kept:** no combined run, and the Phase 1 model is the reference.
- **Exactly one arm kept:** that arm is the Phase 1 model, with no new run.
- **Two or more kept:** one new run (3 seeds × 5 folds), scored the same way. It's reported against the reference and against each kept arm, with no gate.

## Reported

- **Per arm:** Recall@20 hard and clean, with intervals, per seed and per fold; the difference from the reference, hard and clean, with 95% and 98% intervals; the verdict.
- **Kept epochs:** **for every run**, listed in full, with each arm's minimum, median and maximum and the number of runs that kept the final epoch.
- **List arms:** the coverage and ceiling table.
- **Wall time** per run.

## Checks

- **Reference:** each seed's file covers exactly the 2,984 hard and 2,984 clean queries, and reproduces 43.77% and 47.54%.
- **`ep80`:** its epochs 1 to 40 match the reference's recorded slice values.
- **Width-128 builder:** at width 64 it gives exactly `qf2.make_model("qf_sum", seed)`'s weights, for every seed.
- **Wide lists:**
  - the 256 list equals `retrieval.wide_pool`;
  - the ~115 union list without the excluded proteins ⊆ the 256 list ⊆ the 512 list;
  - compact rows expand to arrays identical to `qf.build_row`'s for the same list (sample rows).
- **Every arm:**
  - its held-out rows cover exactly the reference's queries;
  - its checkpoints are hashed;
  - all its runs carry one code hash.

## Order and compute

1. `listwise`, then `ep80`, then `w128`.
2. Build the wide rows, then `list256`, then `list512`.
3. The combined arm, if one is needed.

Each arm is scored when its 15 runs finish, and its verdict doesn't depend on the order. The rough estimate is 15 to 20 hours of CPU time before the combined arm. `list512` runs one at a time if one fold's rows plus training need more than about 3 GB of memory. This changes only the wall time.
