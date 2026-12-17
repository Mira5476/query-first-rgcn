# What is the name signal? Results (no network training)

4 December 2026. Plan: `NAMES_PLAN.md`, fixed before computing. The user
confirmed protein names are allowed. The team's exact queries and
~115-candidate lists; matched seeds 11, 17, 31; combiners are the team's
`fusion.py`, cross-fitted as in amendment 3. Intervals: the team's group
bootstrap (5,000 resamples, seed 20261119).

## Headline

- **About two-thirds of the name gain is gene-symbol prefixes.** A rule that
  counts how many inputs share a candidate's symbol prefix reproduces **68%**
  [42%, 91%] of SapBERT's combiner gain (hard input). SapBERT adds +0.25
  [+0.06, +0.44] beyond the prefix rule.
- **Placeholder-named proteins are essentially absent here.** Only 19 of the
  10,849 pathway proteins have one; they make up 105 of 230,376 hidden-member
  occurrences (0.05%), and none of SapBERT's 16,932 new hits. So this benchmark
  cannot test whether names help with poorly characterised proteins. Its
  members are, almost by construction, proteins with known functions.

## a. The symbol-prefix rule

| | Hard input | Clean input |
| --- | --- | --- |
| Prefix rule alone, Recall@20 | 30.36% | 33.03% |
| (`sapbert_sim` alone, for reference: amendment 2) | 38.36% | 41.32% |
| System alone | 45.68% | 49.19% |
| `comb_sys_qf` (system + `qf_sum`) | 45.73% | 49.25% |
| `comb_sys_qf_prefix` (+ prefix rule) | 46.22% | 49.70% |
| `comb_sys_qf_sim` (+ `sapbert_sim`) | 46.47% | 49.99% |

| Contrast, hard input | Points | 95% | Nominal 98% |
| --- | --- | --- | --- |
| `comb_sys_qf_prefix` − system | +0.53 | [+0.22, +0.85] | [+0.18, +0.93] |
| `comb_sys_qf_prefix` − `comb_sys_qf` | +0.49 | [+0.18, +0.81] | [+0.13, +0.86] |
| `comb_sys_qf_sim` − system | +0.78 | [+0.44, +1.13] | [+0.38, +1.20] |
| `comb_sys_qf_sim` − `comb_sys_qf_prefix` | +0.25 | [+0.06, +0.44] | [+0.03, +0.47] |
| **Share of the SapBERT gain reproduced by the prefix rule** | **0.68** | **[0.42, 0.91]** | |

Clean input: prefix − system +0.51 [+0.20, +0.85]; SapBERT beyond prefix
+0.29 [+0.09, +0.49]; share reproduced 0.64 [0.37, 0.86].

**Reading.** Most of what names contribute is naming convention: proteins in
the same complex or family often share a symbol prefix (curators assigned
those symbols knowing the function). That is real information, but it is
partly curated knowledge about function, not something learned from the
graph. The remaining third from SapBERT is unexplained here; it could be finer
symbol similarity or synonyms.

## b. Placeholder names

| Hard input (summed over queries × seeds) | Count |
| --- | --- |
| SapBERT's new hits (in its top 20, not the system's) | 16,932 |
| … of which placeholder-named | 0 |
| Hidden-member occurrences | 230,376 |
| … of which placeholder-named | 105 (0.05%) |

Clean input: 18,085 new hits, 6 placeholder-named.

## Check

Rerunning amendment 3's arms here reproduced their levels to two decimals and
the system's rows exactly, but 5 of 35,808 combiner rows differ by one hit.
This run used one CPU thread where amendment 3 used two, which changes
floating-point results enough to flip a few near-ties. The difference in
means is under 0.001 points.

## Files

`names.py`; `out/overlap/rows_names.csv`, `results_names.json`, `names.log`.
