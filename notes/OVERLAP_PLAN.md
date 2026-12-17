# Do the summed query-first model and MOTIF find different members? Plan, fixed before computing anything

Written 4 December 2026, 17:25, at the user's request, before any overlap
figure was computed. A diagnostic only: no training and no refitting. It
decides whether a `qf_sum` + MOTIF + rules combiner is worth building.

## Inputs

- **`qf_sum`**, seeds 11, 17 and 31: the saved step-B checkpoints, each fold's
  model scoring its own held-out fold (out of fold), on the team's 2,984 hard
  queries and their ~115-candidate lists. Per-candidate scores come from
  running the saved checkpoints forward on the cached query graphs (inference
  only).
- **Fine-tuned MOTIF alone**, strict rule, out of fold, seeds 11, 17 and 31, on
  the same queries and lists. Each query's top 20 is rebuilt from saved
  per-candidate scores. **If only hit counts are saved, stop and report what is
  missing. Nothing is refitted to get them.**
- **Top 20:** visible listed candidates, ties broken by `kg.tie`, exactly as
  `team_recall` does.

## Per query

1. **Overlap:** the number of proteins shared by the two top-20 lists, for
   three kinds of pair:
   - `qf_sum` vs `qf_sum`: seed pairs 11–17, 11–31, 17–31;
   - MOTIF vs MOTIF: the same three seed pairs;
   - `qf_sum` vs MOTIF: matched seeds 11–11, 17–17, 31–31.
2. **Union recall:** recorded hidden members in either top 20, divided by
   `den` (size − 5), for the same pairs. A union holds up to 40 picks, so
   unions are compared only with each other, never with Recall@20.
3. **Unique hits:** hidden members in `qf_sum`'s top 20 but not MOTIF's, and
   the reverse (matched seeds).

Each kind of pair is the mean over its three pairs.

## Reported

- Means for each kind of pair: hard input (primary), clean input (secondary,
  where both models' clean scores exist).
- **Primary contrast:** union recall (`qf_sum` ∪ MOTIF) − union recall
  (MOTIF ∪ MOTIF), paired by query: per query, the mean over the three matched
  pairs minus the mean over the three MOTIF seed pairs; then averaged over a
  pathway's four draws; then the team's group bootstrap (5,000 resamples over
  overlap groups, seed 20261119). Reported with its 95% interval and the
  nominal 98% interval (the 1st and 99th percentiles of the same resamples).

## Decision rule (fixed now)

**Build the combiner only if the primary contrast is at least +1.0 point and
the lower end of its 95% interval is above zero.**

## Outputs

Per-query rows in `out/overlap/`; results in `OVERLAP_RESULTS.md`.

## Stopped before computing, 4 December 2026, 17:40

No saved per-candidate scores or top-20 lists exist for **strict, out-of-fold,
fine-tuned MOTIF alone**. Searched `GroupWork/csci-5922-project/`:

- `primekg-pathway-completion/results/recorded/crossval_strict_rows.csv.gz` and
  `P26/results_strict/scores.csv.gz`: hit counts and recall per query only.
- The team's pipeline discards the cross-fitted models after scoring; the 48
  checkpoints in `assets_manifest.json` are from `motif_stage3` and P22, none a
  strict cross-fit MOTIF.
- `P24/results/oof_top20_lists.csv.gz`: MOTIF alone, out of fold, seeds 11/17/31,
  all 2,984 hard queries, ranked top 20, but under the **version 1.0 rule**
  (only the query's overlap group masked) with that rule's candidate lists
  (44.8% recall against strict 43.66%). Hard input only.
- `P29/results/stage1/scores/` (system `baseline` = frozen P27a: MOTIF + rules
  + path evidence) and `P31/results/scores/` (systems on the 256 list):
  strict, per-candidate scores, but combined systems, not MOTIF alone.

Nothing was computed and no rule applies yet. What to use instead is the
user's decision.

## Amendment 1, 4 December 2026, 17:30 (the user's decision, before any overlap figure was computed)

- **The reference is the strict, out-of-fold combined system:** P29 stage 1
  `baseline` (frozen P27a: MOTIF + rules + path evidence), seeds 11, 17 and 31,
  not MOTIF alone. No strict MOTIF-alone rankings exist without refitting. The
  question becomes: **does `qf_sum` find hidden members that the team's current
  best system on the ~115-candidate list misses?**
- **P24's MOTIF-alone top-20 lists were considered and not used.** They come
  from the version 1.0 rule (only the query's overlap group masked) with that
  rule's candidate lists (44.8% recall, against 43.66% strict), so overlap
  differences would mix the two protocols with the two models.
- **Checks before any overlap number; stop and report if any fails:**
  1. *Coverage:* P29 `baseline` scores exist for all 2,984 hard queries in every
     fold and seed.
  2. *Lists line up:* for every query, P29's candidate list holds the same
     proteins as `qf_sum`'s.
  3. *Reproduction:* top-20s rebuilt from the P29 scores (visible candidates,
     ties by `kg.tie`) reproduce the recorded per-query hit counts exactly,
     giving 45.68% overall.
- Then the plan runs as written with "MOTIF" replaced by "system" throughout:
  pairs `qf_sum` vs `qf_sum`, system vs system, `qf_sum` vs system (matched
  seeds); primary contrast union recall (`qf_sum` ∪ system) − union recall
  (system ∪ system), paired by query, the team's group bootstrap, 95% and
  nominal 98% intervals. **Decision rule unchanged.** Clean input as a
  secondary result if P29 has it.

## Amendment 2, 4 December 2026, 17:45 (the user's request, before any figure below was computed)

A further no-training diagnostic before the combiner's nested runs: **does a
third, text-based model add hidden members beyond `qf_sum` + system?** Taken
with amendment 1's result visible (+1.46 [+1.07, +1.87]).

- **Third models (no training):**
  1. `qf_text`: the saved checkpoints. First check: rescoring must reproduce
     every recorded per-query hit count (34.61% hard). **Stop if it doesn't.**
     The same check is applied to `qf_text_shuffled`.
  2. `qf_text_shuffled`: the saved checkpoints; the control for "names vs any
     different model".
  3. `sapbert_sim` (exploratory): each visible listed candidate scores the
     mean of its four highest cosine similarities to the five inputs' SapBERT
     vectors (L2-normalised cached CLS; a protein with no vector has all
     similarities 0, so it scores 0). Top 20 by score, ties by `kg.tie`. No
     seed: the same list is used with every seed.
- **Per query, hard input, matched seeds s = 11, 17, 31:** union recall of
  three top-20 lists (hidden members in any of them ÷ `den`):
  - `qf_sum`(s) ∪ system(s) ∪ X(s), for X = `qf_text`, `qf_text_shuffled`,
    `sapbert_sim`;
  - **control:** `qf_sum`(s) ∪ system(s) ∪ `qf_sum`(s′), with s′ the next seed
    in the cycle 11 → 17 → 31 → 11.
  Each is averaged over the three seeds, then over a pathway's four draws.
- **Primary contrast:** (`qf_sum` ∪ system ∪ `qf_text`) − control, paired by
  query, the team's group bootstrap (5,000 resamples, seed 20261119), 95% and
  nominal 98% intervals.
- **Secondary:** `qf_text` − `qf_text_shuffled` in the same three-list setup
  (names vs model diversity), and `sapbert_sim` − control.
- **Also reported:** each third model's unique hits (hidden members in its top
  20 but in neither `qf_sum`'s nor the system's), and the 10 pathways where
  `qf_text` adds the most over the control, with their sizes.
- **Decision rule (fixed now):** include `qf_text` in the combiner's nested
  runs only if the primary contrast is at least +1.0 point and the lower end
  of its 95% interval is above zero. Otherwise run the two-model combiner as
  planned.
- Clean input as a secondary result. Results under a new heading in
  `OVERLAP_RESULTS.md`.

## Amendment 3, 4 December 2026, 18:05: POST HOC (the user's request, after amendment 2 and its post-hoc checks were seen)

**A correction first.** The post-hoc random-list comparison was confounded by
list size. A random 20 adds about 16 proteins outside the system's top 20;
`qf_sum` adds about 5.5. Union recall rewards more new proteins, so equal
union gains mean `qf_sum`'s new picks hit members about three times as often
per pick. The conclusion "no better than random" drawn from it was wrong.

### 1. Size-matched check (no training)

For each hard query and matched seed s = 11, 17, 31:
- k = the number of `qf_sum`(s) top-20 proteins not in system(s)'s top 20.
- (a) `qf_sum`'s k new picks; (b) the system's ranks 21 to 20+k on the same
  list (what a combiner would trade them against); (c) k visible listed
  candidates outside the system's top 20, drawn at random (seed
  [779, path, draw, s]).
- **Member rate per pick** = hidden members among the picks ÷ picks, pooled over
  all queries and seeds. Intervals: the team's group bootstrap (5,000
  resamples over overlap groups, seed 20261119) of the pooled ratio, 95% and
  nominal 98%. Reported: the rates for a, b and c; **a − b**; and (a) split by
  the pick's `qf_sum` rank (1–5, 6–10, 11–20).
- Repeated with `sapbert_sim` in place of `qf_sum` (its one list against each
  seed's system).
- Clean input as a secondary result.

### 2. A learned combiner (option 2), cross-fitted on existing out-of-fold scores

- **Recipe:** the team's `fusion.py`, imported unchanged (P25's): each source
  contributes its z-score and rank fraction within the query's visible list; a
  16-unit network, pairwise loss, 15 epochs, batches of 64 queries, AdamW
  0.003, weight decay 0.0001, training-set standardisation.
- **Cross-fitting:** for each fold k and seed s, fitted on the hard queries
  (draws 20 to 23) of the other four folds, using their existing out-of-fold
  scores (system(s), `qf_sum`(s), `sapbert_sim`), with seed s; applied to fold
  k's hard and clean queries. Ranked by combiner score, ties by `kg.tie`.
- **Arms:** `comb_sys` (control: the system's own score through the same
  combiner); `comb_sys_qf` (system + `qf_sum`); `comb_sys_qf_sim` (+
  `sapbert_sim`; **protein names are information from outside the graph**, so
  this is a separate arm). Reference: the system alone (45.68% hard).
- **Reading of "the combiner gains", fixed now:** the team's own P25 rule —
  `comb_sys_qf` beats the system alone by at least 1.0 point on hard input
  with its 95% interval above zero. A smaller gain with its interval above zero
  is reported as such. Also reported: each arm minus `comb_sys`.
- **Caveat (fold leak):** a training query's `qf_sum` and system scores come
  from models fitted on folds that include the evaluation fold, a second-order
  dependence (the team's P25 caveat). P26 found that full nesting left P25's
  fusion gain essentially the same (+0.89 nested against +0.85), but that is
  evidence about their inputs, not a guarantee here.
- Only if the combiner gains are the nested runs (option 1) worth doing.
