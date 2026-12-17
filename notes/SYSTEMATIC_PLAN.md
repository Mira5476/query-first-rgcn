# Systematic screens: complex completion and mined rules. Plan, fixed before computing

Written 6 December 2026, 04:00, at the user's request. Every earlier result was visible when it was written (`SUMMARY.md` through `PHASE1_RESULTS.md`). It runs on CPU while Phase 3a runs on Colab, with no network training. Results go in `SYSTEMATIC_RESULTS.md`.

## Split roles (as before)

- **Inner validation slices:** not needed here, because nothing is tuned (every threshold below is fixed now).
- **Cross-fitted held-out folds:** used only for the gated screen and the combiner arms.
- **Mined rules:** learned on the training folds only.
- **The 134 development and 125 reserved pathways:** untouched.

## Done before this plan was written (disclosed)

- **Hierarchy direction:**
  - `kg.csv` (on the Mac, SHA-256 `0a5a010f…`) lists every edge twice: the original first, the reversed copy about 2.7 million rows later.
  - On PrimeKG's HPO edges, the first copy has x = parent and y = child in 17,361 of 18,736 pairs when checked against the Mac's `hp.obo` (v2026-09-01), and the reverse in 0. The rest presumably reflect ontology changes between versions.
  - So the first copy of each `cellcomp_cellcomp` pair is read as parent → child. No GO ontology file could be downloaded (blocked here and on the Mac), and neither could CORUM, **so CORUM is not used**.
- **Complex sets:** built as specified below. They hold 2,094 descendants of GO:0032991 and 690 terms with 2–100 members among the team's 10,849 proteins (median size 4).
- **Firing check:** on 400 fold-0 **training** queries (256 lists, no near-copy guard, no held-out query), the complex rule fired in 36% of queries, for a median of 0 candidates per query. 70% of firing candidates were members, against a 6.9% base rate. Seeing this, the user chose how the screen counts picks (below).

## Reference

- **System:** the team's **P31 system B on the 256-candidate lists**: 46.14% hard, 49.75% clean.
- **Inputs:** the per-candidate scores, candidate lists and member labels from the P31 score files, as in the names test (`out/names256/qrows.pkl`, seeds 11, 17 and 31). They are checked again here by rebuilding every query's top 20 (ties by `kg.tie`), which should reproduce 46.14% and 49.75%. **This stops the screen if they differ.**

## New score 1: complex completion (no training)

- **Complexes:**
  - GO cellular-component terms in `kg.csv` that are descendants of "protein-containing complex" (GO:0032991), through `cellcomp_cellcomp` parent → child edges.
  - Members are the proteins linked to the term by `cellcomp_protein`, as recorded (direct annotations, not propagated up the hierarchy), among the team's 10,849 proteins.
  - Kept if they have 2 to 100 members.
- **Information source:** the team's graph uses molecular-function terms only, so **these annotations are information from outside the team's graph** (the same PrimeKG file). Every arm using them is labelled.
- **Score, fixed by the user:**
  - For candidate c: the maximum, over complexes K containing c with at least 2 of the query's 5 inputs, of |inputs ∩ K| / √|K|.
  - Candidates in no such complex score 0. Ties go by `kg.tie`.
  - The 5 inputs include the wrong one on hard input.
- **Near-copy guard:**
  - **Primary version (`complex`):** for each query, drop every complex with Jaccard ≥ 0.5 to that query's own pathway (its recorded members). This mirrors the team's overlap groups.
  - **Secondary version (`complex_noguard`):** keeps every complex. It is reported only, labelled, and is not eligible for the combiner.

## New score 2: mined rules (learned out of fold)

- **Features:** for each query and listed candidate c, all on the strict-masked graph of the query's held-out fold k (`masked_membership(u, (k,))`, the team's strict rule), with the 5 inputs:
  - **interact:** the number of inputs c interacts with;
  - **function:** the number of inputs sharing at least one molecular-function term with c;
  - **two-step:** the number of inputs reachable from c through one intermediate protein (c – x – input);
  - **pathway:** the largest number of inputs in any strict-masked training pathway that contains c.
- **Rules:**
  - Atoms are "feature ≥ t" for t = 1, 2, 3, giving 12 atoms.
  - Each atom alone, and every pair of atoms on different features, gives **66 rules**. The user's examples are among them, e.g. "interact ≥ 2" and "function ≥ 1 AND interact ≥ 1".
- **Learning, for held-out fold k:**
  - Precision is (members ÷ firings) over every (query, candidate) pair from the **training queries of the other folds**: training and slice parts, hard input, draws 20 to 23, on their own 256 lists. These are the team's `wide_pool` lists under the strict mask, the Phase 1 rows.
  - A rule is **kept if it fires at least 50 times and its precision is at least twice the base rate** (members ÷ all pairs).
- **Score (AnyBURL-style maximum aggregation):**
  - Candidates are ordered by the highest precision among their firing kept rules. Ties are broken by the next-highest, then the next (as AnyBURL does), and any remaining ties by `kg.tie`. Candidates with no firing rule score 0.
  - For the combiner, the scalar score is the highest precision plus a tie-break term, smaller than any gap between distinct values, that reproduces this order exactly.
- **Readable evidence:** the **top 30 rules**, by precision among rules kept in all five folds, each with its precision (mean and range over folds), firings and lift over the base rate.

## Screen (amendment 3's per-pick test, with the firing definition chosen by the user)

- **Inputs:** each held-out hard query, each seed, and the system's ranking for that seed.
- **Firing novel picks:** the score's top-20 candidates **with a score above 0** that are not in the system's top 20. Their number is k.
- **Compared:**
  - (a) those k picks;
  - (b) **the system's ranks 21 to 20+k for that query**;
  - (c) k random listed candidates outside the system's top 20 (seed [781, pathway, draw, seed, score index]).
- **Member rate per pick:** total members ÷ total picks, pooled across queries and seeds, with the team's group bootstrap of that ratio (5,000 resamples over overlap groups, seed 20261119). 95% and nominal 98% intervals are reported.
- **Also reported:**
  - the number of queries with k = 0, which add nothing to the rates;
  - the **firing rate**, the share of query-seeds with k ≥ 1;
  - mean k over all queries and over firing queries.
- **Secondary (labelled):**
  - the **literal** version, which counts every pick in the top 20 that is not in the system's top 20, including zero-score candidates ordered by `kg.tie`;
  - clean input;
  - `complex_noguard`.
- **Rule, fixed now:** a score (`complex`, `mined_rules`) goes into a combiner arm **only if its firing novel picks beat the system's next ranks, with the 95% lower end of (a − b) above zero**, on hard input.

## Combiner (only for scores that pass)

- **Recipe:** the team's P25 recipe (`fusion.py` unchanged), with 2 torch threads.
- **Cross-fitting, as in the names test:** for fold k and seed s, the combiner is fitted on the other four folds' hard queries and applied to fold k's hard and clean queries. Candidates are ranked by combiner score, ties by `kg.tie`.
- **Arms for each passing score X:**
  - **system + X + X_fired**;
  - **system + `sapbert_sim` + X + X_fired**, where `sapbert_sim` is outside-graph information (gene-symbol names);
  - X_fired is the 0/1 "rule fired" feature (score above 0).
- **Controls, rerun for reference:** `comb_sys` (system alone) and system + `sapbert_sim`. They should reproduce the names test.
- **Adoption, the team's rule:** each arm − system, hard input, paired by query, team's group bootstrap.
  - **Adopt** if the gain is at least **+1.0** with the **95% lower end above zero**;
  - **"positive, below threshold"** if the 95% interval is above zero but the gain is under 1.0;
  - "no gain shown" if the interval includes zero;
  - "a loss" if it lies below zero.
- **Clean safeguard:** arm − system on clean input. A 95% interval entirely below zero is flagged as a loss on all-genuine input.
- **Also reported:** (system + `sapbert_sim` + X) − (system + `sapbert_sim`), the new score's increment beyond the names.
- **Fold-leak caveat (as before):** each training query's system scores come from models fitted on folds that include the evaluation fold. The mined rules used for the other folds' queries were learned on folds that include the evaluation fold too, which is the same second-order dependence. In the team's P26 check, full nesting left the comparable fusion gain essentially unchanged (+0.89 against +0.85). The complex score involves no training.

## Checks

- **System:** reproduces 46.14% hard and 49.75% clean from the per-candidate scores.
- **Lists:** P31's held-out lists equal the team's `wide_pool` lists (Phase 1 rows) for every query.
- **Complexes:** the complex counts and the number of complexes the near-copy guard removes per query are reported.
- **Rules:** the rule features recomputed for a sample of candidates by direct graph lookups equal the vectorised ones.
- **Combiner:** the controls reproduce the names test's `comb_sys` and arm A.

## Amendment 1 (6 December 2026, 04:20, before any score, screen or combiner result was computed)

- **Duplicates in the names-test cache:**
  - The first run stopped at its first check. The held-out query cache from the names test (`out/names256/qrows.pkl`) holds every query **4 times**: 71,616 rows instead of 17,904.
  - The cause: `names256.py` listed each held-out pathway once per draw (from `training_queries`) and then looped over the draws again.
  - All 53,712 extra rows are exact copies, and the system levels still reproduce 46.14% and 49.75%.
- **Effect on the names test:**
  - Its averages and bootstrap intervals are unaffected (identical copies average out).
  - **Its combiners (`comb_sys`, A, B, C, including the +0.93 result) were fitted on every training query repeated 4 times**, which is not the team's recipe.
  - No other script has this pattern.
- **Here:** the cache is reduced to the first copy of each query (17,904 rows), so every combiner below is fitted on each query once, as the team's recipe does.
- **Controls:** the controls (`comb_sys` and system + `sapbert_sim`) are **run whether or not a score passes**, so a corrected value for the names test's arm A is available. They are reported beside the names test's recorded values instead of being required to reproduce them. The names test's arms B and C are not rerun here.
