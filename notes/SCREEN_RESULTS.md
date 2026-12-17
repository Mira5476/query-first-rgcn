# Screening extra combiner inputs: results

4 December 2026. Plan: `SCREEN_PLAN.md`, fixed before computing. No network
training; 2 torch threads. The team's exact 2,984 hard queries and
~115-candidate lists; seeds 11, 17, 31.

## Verdict

**No variant passes.** For every one, the new picks hit members less often
than the system's own next-ranked candidates, with the 95% interval of the
difference entirely below zero. By the rule fixed in advance, **no combiner arm
is run.** A proposal for evidence-specific models follows, as the plan says.

## The screen, hard input

Member rate per pick, pooled over queries and seeds; (a) the variant's new
picks (in its top 20, not the system's); (b) the system's ranks 21 to 20+k;
(c) random listed candidates outside the system's top 20. Differences in
points per pick, team group bootstrap.

| Variant | New picks per query | (a) | (b) | (c) | a − b | 95% | Nominal 98% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qf` (mean, 20 epochs) | 7.0 | 14.7% | 20.0% | 5.8% | −5.34 | [−6.56, −4.11] | [−6.82, −3.91] |
| `qf_sum` (20 epochs) | 5.5 | 17.9% | 21.3% | 6.0% | −3.34 | [−4.70, −2.14] | [−4.94, −1.99] |
| `qf_sum_40` | 5.3 | 18.9% | 21.0% | 5.9% | −2.01 | [−3.02, −0.99] | [−3.20, −0.80] |
| `loo_1` | 6.3 | 17.7% | 20.6% | 5.8% | −2.81 | [−3.66, −1.95] | [−3.84, −1.81] |
| `loo_2` | 6.3 | 17.9% | 20.6% | 5.9% | −2.75 | [−3.67, −1.79] | [−3.82, −1.63] |
| `loo_3` | 6.3 | 17.9% | 20.7% | 6.1% | −2.81 | [−3.87, −1.77] | [−4.03, −1.61] |
| `loo_4` | 6.3 | 17.8% | 20.8% | 6.1% | −2.98 | [−3.87, −2.04] | [−4.03, −1.87] |
| `loo_5` | 6.3 | 18.1% | 20.6% | 5.9% | −2.52 | [−3.43, −1.53] | [−3.59, −1.33] |

Clean input (secondary) agrees: a − b ranges from −1.07 [−2.18, −0.07]
(`qf_sum_40`) to −4.67 [−6.11, −3.28] (`qf`); none passes.

- **Check:** `qf_sum`'s row reproduces amendment 3's figures exactly (17.9%,
  21.3%, −3.34 [−4.70, −2.14]).
- **Better models get closer, but none crosses:** −5.3 (mean), −3.3 (summed),
  −2.0 (summed, 40 epochs). Every variant's new picks are about three times as
  good as random.
- **Leaving one input out makes the picks slightly worse, not more
  complementary:** the five `loo` variants (−2.5 to −3.0) all trail the full
  `qf_sum_40` (−2.0). Dropping an input loses more true evidence than it removes
  decoy noise.

## Proposal (not run): evidence-specific query-first models

Three `qf_sum_40` models, each trained on local graphs that keep only one kind
of evidence (plus the query's links to its inputs):

| Model | Keeps | Rationale |
| --- | --- | --- |
| `qf_ppi` | protein interactions | physical neighbourhood only |
| `qf_func` | protein–function links | shared molecular function only |
| `qf_memb` | training-pathway memberships | co-membership in other pathways only |

**Why they might help:** the system and `qf_sum_40` both read all three kinds of
evidence together, so their errors are alike. A model restricted to one kind
makes different errors, which is what a combiner needs.

**Why they might not, from the evidence so far:** across this screen, weaker
models have produced less accurate new picks, and a single-evidence model
will be weaker than `qf_sum_40` alone. The team's P27a addendum also found
that the path-evidence gain came mainly from molecular paths (+0.75) and
hardly at all from membership paths alone (+0.07).

**How it would run, if approved:**
1. **A free first look (no training):** rescore `qf_sum_40` with two of the three
   evidence kinds removed from each local graph, and put the three ablated
   variants through this same screen. A trained single-evidence model would
   do better than an ablated one, but an ablation that is far from passing
   would argue against spending the training time.
2. **If any ablation comes within reach** (rule to be fixed before the screen),
   train the three models (3 kinds × 3 seeds × 5 folds = 45 runs, about 2 to 3
   hours on two cores), screen them with the same rule, and only then build a
   combiner arm.

## Files

`screen.py`; `out/screen/rows_screen.csv`, `results_screen.json`.
