# Phase 0: plan, fixed before computing

Written 5 December 2026, 07:20, at the user's request, with every earlier
result visible (`SUMMARY.md`). Phase 0 runs on CPU.

## Split roles (apply to every phase from now on)

- **Inner validation slices:** diagnostics and tuning only.
- **Cross-fitted held-out folds:** only the gated comparison that decides each
  phase.
- **The 134 development and 125 reserved pathways:** untouched until a final
  confirmation agreed with the user's group.

Phase 0 uses inner slices only. No held-out-fold result is computed or read.

## 1. Learning curve (`qf_sum`, 40 epochs, recipe unchanged)

- **Recipe:** `qf_sum_40`'s (`qf3.py`): summed messages, six layers, batches of
  32 queries, AdamW 0.001, weight decay 0.0001, clipping 1.0, 40 epochs
  cycling draws 20 to 23, initial weights identical to `qf_sum`'s at the
  training seed. Hard input. 1 torch thread per run, two runs at a time.
- **Slice halves.** In each fold, the inner slice (`fold_parts`: 15% of the
  training overlap groups, seed [42, 2, k]) is split by overlap group into
  halves A and B: groups shuffled with seed [5050, k], ordered by size (largest
  first, stable), each assigned to the half with fewer pathways so far (ties
  to A). **Half A picks the kept epoch** (Recall@20 on its hard queries, draws
  20 to 23, best epoch kept, earliest on a tie); **half B is scored** at that
  epoch. Neither half changes across subset sizes.
- **Training subsets.** The fold's training pathways (outside the slice),
  grouped by overlap group; for draw d = 0, 1, 2 the groups are permuted once
  with seed [6060, k, d], and the subset for a fraction f is the shortest
  prefix holding at least f of the training pathways. Subsets are therefore
  nested within a draw (25% ⊂ 50% ⊂ 75% ⊂ 100%).
- **Sizes and seeds:** 25%, 50%, 75% and 100%, three draws each, all five
  folds (60 runs). The training seed for draw d is 11, 17 or 31 at every size;
  at 100% the three runs differ only in that seed.
- **Scoring:** Recall@20 on half B (hard, draws 20 to 23; the team's
  `recall_at_k` on the ~115-candidate lists). A unit is a (fold, pathway); its
  value is the mean over query draws and the three training draws. Intervals:
  the team's group bootstrap (5,000 resamples over overlap groups, seed
  20261119); a pathway that falls in several folds' halves B is resampled with
  its overlap group as one block.
- **Reported:** Recall@20 per size with 95% intervals and per fold; the mean
  number of training pathways per size; recall against log2(training
  pathways) (table, a least-squares slope per doubling, and a figure).
- **Rule (fixed now):** **"data-limited"** (Phase 2 goes first) if 100% beats
  75% by at least +0.5 points with the 95% lower end above zero, paired by
  (fold, pathway). Otherwise Phase 3 goes first.

## 2. Where the misses are (descriptive, on the slices)

- `qf_sum_40`'s saved checkpoints (seeds 11, 17, 31), each fold's model on its
  own fold's full inner slice, hard input, draws 20 to 23. Those slices chose
  the kept epochs, so the figures are slightly optimistic. Descriptive only.
- Each hidden member (recorded members minus the query's six excluded
  proteins) is classed as: **not on the list**; **recovered** (ranks 1 to 20);
  **ranks 21 to 40**; **ranks 41+** (ranks within the visible list by score,
  ties by `kg.tie`).
- Broken down by the query's number of hidden members: **5–10, 11–20, 21–40,
  41–95**. Shares of hidden-member occurrences, pooled over queries and seeds,
  with query and pathway counts per band.

## 3. GPU timing probe (written here, run by the user on Colab or a Mac)

`colab_probe.py` and `PROBE_README.md`:

- Loads its inputs from a folder (Google Drive on Colab): the team's
  `edges.npz`, `config.py`, `data.py`, `retrieval.py` (listed with sizes in the
  README). Builds everything else itself.
- Device chosen automatically: cuda, then mps, then cpu (overridable).
- Times, with seconds per step and peak memory:
  a. `qf_sum` training on local query graphs (batch 32, 50 steps);
  b. a whole-graph query-conditioned forward + backward over the full
     strict-masked graph (all proteins, function terms and training pathways
     of one fold), six layers, summed messages, at widths 64 and 128 and
     batches of 4 and 16 queries.
- Prints projected GPU hours for Phase 2 (pretraining set count and epochs as
  parameters) and Phase 3 (5 folds × 3 seeds × 40 epochs, about 2,000 queries
  per fold), for both the local-graph and whole-graph approaches.
- Save-and-resume: every completed measurement is written to a results file
  and skipped on rerun; the training timing checkpoints model and optimiser.
- Tested here on CPU for correctness only (small settings); CPU timings are not
  results.

Results go in `PHASE0_RESULTS.md`.
