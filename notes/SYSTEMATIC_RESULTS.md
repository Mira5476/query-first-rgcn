# Systematic screens: complex completion and mined rules. Results

6 December 2026, 04:35. Plan: `SYSTEMATIC_PLAN.md`, fixed before computing, plus amendment 1, added after the first run stopped at a check and before any score or result existed. It ran on CPU with no network training.

The held-out folds were used only for the screen and the combiner controls, and the mined rules were learned on the training folds only. The 134 development and 125 reserved pathways were not touched.

## Verdict

**Neither new score passes the screen, so neither enters a combiner arm.** On hard input, each score's firing novel picks are **members less often than the system's next ranks**:

| Score | Firing novel picks: member rate | System's ranks 21 to 20+k | **Picks − next ranks** [95%] (nominal 98%) | Random picks | Picks − random [95%] |
|---|---|---|---|---|---|
| `complex` (near-copy guard, primary) | 36.00% | 42.20% | **−6.20 [−9.57, −2.85]** (−10.14, −2.28) | 6.26% | +29.74 [+11.97, +44.84] |
| `mined_rules` | 10.52% | 22.71% | **−12.19 [−17.25, −7.20]** (−18.12, −6.75) | 4.12% | +6.40 [+3.47, +10.54] |

Both scores pick members far more often than random candidates do. But the system already ranks those candidates highly, so the members a score adds beyond the system's top 20 are fewer than the system itself would add at its next ranks. Under the plan, this phase stops here, and no combiner arm with a new score was fitted.

## The screen in detail (hard input; 2,984 queries × 3 seeds = 8,952 query-seeds)

| Score | Query-seeds firing (k ≥ 1) | k = 0 (of 8,952) | Queries with k = 0 at every seed | Mean k (when firing) |
|---|---|---|---|---|
| `complex` | 24.4% | 6,771 | 2,242 | 1.71 (7.00) |
| `complex_noguard` *(secondary)* | 28.8% | 6,374 | 2,110 | 2.28 (7.90) |
| `mined_rules` | 95.4% | 414 | 122 | 10.26 (10.75) |

Query-seeds with k = 0 contribute no picks to the rates.

Secondary results (labelled):

| Score, version, input | Picks | Next ranks | Picks − next ranks [95%] |
|---|---|---|---|
| `complex_noguard`, firing, hard | 47.25% | 50.16% | −2.92 [−8.72, +4.10] |
| `complex`, firing, clean | 36.18% | 42.46% | −6.29 [−9.83, −2.78] |
| `mined_rules`, firing, clean | 12.24% | 24.61% | −12.37 [−16.79, −7.87] |
| `complex`, literal top 20, hard | 5.68% | 17.15% | −11.47 [−14.49, −8.64] |
| `complex_noguard`, literal top 20, hard | 8.19% | 16.72% | −8.53 [−10.20, −6.80] |
| `mined_rules`, literal top 20, hard | 8.48% | 19.92% | −11.43 [−15.82, −7.31] |

- **Without the near-copy guard:** the complex picks' member rate rises from 36% to 47%, and their gap to the next ranks shrinks to −2.92, with an interval that includes zero. That version keeps complexes that nearly duplicate the query's own pathway, so it isn't eligible.
- **The literal top 20:** this version is dominated by zero-score candidates ordered by the tie key. In about three quarters of query-seeds the complex rule doesn't fire at all, as the training-query check before the plan suggested.

## Complex completion

- **The complexes:**
  - 2,094 GO cellular-component terms lie under "protein-containing complex" (GO:0032991) in `kg.csv`'s hierarchy.
  - 690 of them have 2 to 100 members among the team's 10,849 proteins (median size 4), covering 3,339 proteins.
  - The team's graph uses molecular-function terms only, so these cellular-component annotations are **information from outside the team's graph** (the same PrimeKG file).
- **Hierarchy direction:** read from `kg.csv`'s first copy of each edge. On PrimeKG's HPO edges, that convention matches `hp.obo` in 17,361 of 18,736 pairs and contradicts it in 0.
- **CORUM:** not used, because it couldn't be downloaded here or on the Mac.
- **Firing:** on held-out hard input, 1,113 of 2,984 queries have a complex holding at least 2 inputs.
- **Near-copy guard:** it removed 356 complexes from 337 of those queries.

## Mined rules

- **Learning:** learned separately for each held-out fold, on the other folds' training queries (549,000–643,000 query-candidate pairs per fold, base rate 6.4–7.1%).
- **Kept rules:** of the 66 rules, 29 to 36 were kept per fold (at least 50 firings and at least twice the base rate). **29 were kept in every fold, so the list below has 29, not 30.**
- **Uninformative features:**
  - one molecular-function term covers 71% of the team's proteins, so 91% of candidates "share a function" with at least one input (lift 1.07);
  - 85% "reach" at least one input through one intermediate protein (lift 1.09).

  Neither condition is kept on its own anywhere. The informative conditions are direct interaction with 2 or more inputs and sharing a training pathway with 3 inputs, which is close to what the team's walk and vote rules already measure.

Rules kept in all five folds (precision: mean and range over folds; firings and members: mean per fold; lift over the base rate):

| # | Rule (candidate …) | Precision | Firings | Members | Lift |
|---|---|---|---|---|---|
| 1 | interacts with ≥3 inputs AND shares a training pathway with ≥3 inputs | 0.483 (0.460–0.498) | 2,197 | 1,059 | 7.1 |
| 2 | interacts with ≥2 inputs AND shares a training pathway with ≥3 inputs | 0.395 (0.354–0.420) | 6,203 | 2,441 | 5.8 |
| 3 | interacts with ≥3 inputs AND shares a training pathway with ≥2 inputs | 0.390 (0.376–0.402) | 4,245 | 1,657 | 5.7 |
| 4 | interacts with ≥3 inputs AND reaches ≥3 inputs through one intermediate protein | 0.347 (0.240–0.393) | 16,629 | 5,832 | 5.1 |
| 5 | interacts with ≥3 inputs AND reaches ≥1 input through one intermediate protein | 0.347 (0.241–0.393) | 16,663 | 5,843 | 5.1 |
| 6 | interacts with ≥3 inputs | 0.347 (0.241–0.393) | 16,665 | 5,843 | 5.1 |
| 7 | interacts with ≥3 inputs AND reaches ≥2 inputs through one intermediate protein | 0.347 (0.240–0.393) | 16,657 | 5,839 | 5.1 |
| 8 | interacts with ≥3 inputs AND shares a molecular function with ≥1 input | 0.345 (0.241–0.390) | 16,406 | 5,719 | 5.0 |
| 9 | interacts with ≥3 inputs AND shares a molecular function with ≥2 inputs | 0.345 (0.242–0.389) | 16,334 | 5,681 | 5.0 |
| 10 | interacts with ≥3 inputs AND shares a molecular function with ≥3 inputs | 0.344 (0.240–0.387) | 16,228 | 5,630 | 5.0 |
| 11 | interacts with ≥3 inputs AND shares a training pathway with ≥1 input | 0.312 (0.298–0.323) | 6,770 | 2,117 | 4.6 |
| 12 | interacts with ≥2 inputs AND shares a training pathway with ≥2 inputs | 0.301 (0.288–0.314) | 14,862 | 4,484 | 4.4 |
| 13 | interacts with ≥1 input AND shares a training pathway with ≥3 inputs | 0.293 (0.264–0.316) | 15,377 | 4,497 | 4.3 |
| 14 | interacts with ≥2 inputs AND shares a training pathway with ≥1 input | 0.225 (0.210–0.232) | 25,878 | 5,850 | 3.3 |
| 15 | interacts with ≥1 input AND shares a training pathway with ≥2 inputs | 0.224 (0.213–0.237) | 39,741 | 8,946 | 3.3 |
| 16 | interacts with ≥2 inputs AND reaches ≥3 inputs through one intermediate protein | 0.200 (0.152–0.217) | 65,922 | 13,225 | 2.9 |
| 17 | interacts with ≥2 inputs AND reaches ≥2 inputs through one intermediate protein | 0.199 (0.151–0.216) | 67,108 | 13,366 | 2.9 |
| 18 | interacts with ≥2 inputs AND reaches ≥1 input through one intermediate protein | 0.198 (0.151–0.215) | 67,332 | 13,396 | 2.9 |
| 19 | interacts with ≥2 inputs | 0.198 (0.151–0.215) | 67,424 | 13,407 | 2.9 |
| 20 | interacts with ≥2 inputs AND shares a molecular function with ≥1 input | 0.198 (0.153–0.214) | 66,086 | 13,123 | 2.9 |
| 21 | interacts with ≥2 inputs AND shares a molecular function with ≥2 inputs | 0.198 (0.153–0.214) | 65,582 | 13,019 | 2.9 |
| 22 | interacts with ≥2 inputs AND shares a molecular function with ≥3 inputs | 0.197 (0.152–0.214) | 64,904 | 12,849 | 2.9 |
| 23 | reaches ≥3 inputs through one intermediate protein AND shares a training pathway with ≥3 inputs | 0.169 (0.153–0.176) | 38,325 | 6,482 | 2.5 |
| 24 | reaches ≥2 inputs through one intermediate protein AND shares a training pathway with ≥3 inputs | 0.164 (0.149–0.172) | 42,820 | 6,999 | 2.4 |
| 25 | shares a molecular function with ≥3 inputs AND shares a training pathway with ≥3 inputs | 0.161 (0.148–0.169) | 45,070 | 7,240 | 2.4 |
| 26 | shares a molecular function with ≥2 inputs AND shares a training pathway with ≥3 inputs | 0.161 (0.147–0.170) | 46,872 | 7,506 | 2.4 |
| 27 | shares a molecular function with ≥1 input AND shares a training pathway with ≥3 inputs | 0.160 (0.146–0.168) | 48,215 | 7,645 | 2.3 |
| 28 | reaches ≥1 input through one intermediate protein AND shares a training pathway with ≥3 inputs | 0.159 (0.144–0.167) | 46,732 | 7,378 | 2.3 |
| 29 | interacts with ≥1 input AND shares a training pathway with ≥1 input | 0.150 (0.134–0.158) | 87,830 | 13,233 | 2.2 |

## Correction to the names test (amendment 1)

- **What was wrong:** the names test's held-out cache held every query 4 times, so **its combiners were fitted on each training query repeated 4 times**. Its averages and intervals were unaffected, because the copies are identical.
- **Corrected controls:** rerun here with each query once.

| Arm | Hard | Clean | − system, hard [95%] (nominal 98%) | − system, clean [95%] |
|---|---|---|---|---|
| System (P31 B) | 46.14 | 49.75 | | |
| `comb_sys` | 46.15 | 49.76 | | |
| System + `sapbert_sim` *(outside-graph)*, corrected | 47.04 | 50.51 | **+0.90 [+0.40, +1.41]** (+0.31, +1.52) | +0.76 [+0.25, +1.31] |
| Same arm in the names test (fitted on duplicates) | 47.09 | 50.57 | +0.95 [+0.50, +1.42] | +0.82 [+0.33, +1.37] |

- **Effect:** the duplicates moved the names arm by about +0.05. Its reading is unchanged: positive, below the team's threshold.
- **Not rerun:** the names test's primary arm B (+0.93) and arm C, so their corrected values are not measured here.

## Checks

- **Deduplicated cache:** reproduces the system's 46.14% hard and 49.75% clean.
- **Lists:** P31's held-out lists equal the team's `wide_pool` lists on all 5,968 query-conditions.
- **Rule features:** the vectorised features equal direct graph lookups on 30 of 30 sampled candidates.
- **Controls:** all 17,904 system rows are identical to the names test's. The `comb_sys` and system + `sapbert_sim` rows differ from it on 239 and 2,423 rows, as expected, because the combiners are now fitted without duplicates.

## Disclosures

- **Before the plan was written:**
  - the hierarchy-direction check on HPO;
  - the complex sets were built;
  - the rule's firing frequency was checked on 400 fold-0 training queries (no held-out query). That check led to the user's choice of firing picks.
- **The first run stopped at its first check** because of the duplicated cache. Amendment 1 was added before anything else was computed.

## Files

- **Code and logs:** `systematic.py`; `out/systematic/run.log`.
- **`out/systematic/` results:**
  - `results.json`: every number above;
  - `screen_rows.csv`: one row per score, version, query and seed;
  - `rules_fold*.csv` (all 66 rules per fold) and `top30_rules.csv`;
  - `complexes.json` and `complex_guard_rows.csv`;
  - `combiner_rows.csv`: the controls.
- **Inputs extracted from `kg.csv` on the Mac (SHA-256 in `data/kg_csv.sha256`):** `data/kg_cellcomp_hpo_rows.csv`.
