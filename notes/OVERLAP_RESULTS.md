# Does the summed query-first model find members the team's best system misses? Results

4 December 2026. A diagnostic: no training, no refitting. Plan:
`OVERLAP_PLAN.md` with amendment 1 (the reference is the team's strict,
out-of-fold combined system, P29 stage 1 `baseline` = MOTIF + rules + path
evidence), fixed before any figure was computed.

## Decision

**Build the combiner.** The primary contrast is **+1.46 points**, 95% interval
**[+1.07, +1.87]**, nominal 98% interval [+1.02, +1.98]. The rule fixed in
advance (at least +1.0 point, 95% lower end above zero) is met. The
point estimate clears +1.0 by about half a point; the 98% interval's lower end
sits just above it.

## Checks (all passed before any overlap figure)

| Check | Result |
| --- | --- |
| 1. Coverage: system scores for every hard query, fold and seed | 2,984 × 3 present, 0 missing (clean: also 0 missing) |
| 2. Lists line up | Every query's score vector has exactly as many entries as `qf_sum`'s visible listed candidates (0 mismatches in 17,904) |
| 3. Reproduction | Top-20s rebuilt from the system's scores with our candidate IDs and `kg.tie` reproduce every recorded hit count (0 mismatches in 17,904); 45.68% hard, 49.19% clean |

P29 saved scores but not the protein IDs, so check 2 compares list sizes
directly. That the proteins themselves match follows from check 3: every
hit count across 17,904 rebuilt top-20s reproduces exactly only if each score
lands on the right protein. Separately, `qf_sum`'s rebuilt top-20s reproduce
its step-B hit counts on every query (0 mismatches).

## Results, hard input (746 pathways, 2,984 queries; pathway means)

| Pair | Proteins shared between the two top 20s | Union recall |
| --- | --- | --- |
| system vs system (3 seed pairs) | 18.0 | 47.28% |
| `qf_sum` vs `qf_sum` (3 seed pairs) | 16.7 | 45.34% |
| `qf_sum` vs system (matched seeds) | **14.5** | **48.74%** |

| | Per query |
| --- | --- |
| Hidden members found by `qf_sum` but not the system | 0.99 |
| Hidden members found by the system but not `qf_sum` | 1.54 |
| Recall@20 (for reference only): `qf_sum` / system | 42.69% / 45.68% |

| Contrast | Points | 95% | Nominal 98% |
| --- | --- | --- | --- |
| **Primary: union (`qf_sum` ∪ system) − union (system ∪ system)** | **+1.46** | **[+1.07, +1.87]** | [+1.02, +1.98] |
| Secondary: union (`qf_sum` ∪ `qf_sum`) − union (system ∪ system) | −1.94 | [−2.51, −1.40] | [−2.62, −1.31] |

- By seed, union (`qf_sum` ∪ system) is 48.57%, 48.79% and 48.86%; union
  (system ∪ system) is 47.40%, 47.21% and 47.23% across its three seed pairs.
- The contrast is positive in 448 pathways, negative in 137 and zero in 161.

## Clean input (secondary)

Overlap: system pairs 18.1, `qf_sum` pairs 17.0, `qf_sum` vs system 14.8.
Union recall: 50.81%, 49.09% and 52.39%. Unique hits: `qf_sum` 1.07, system
1.56. Primary contrast **+1.59 [+1.17, +2.03]**, nominal 98% [+1.12, +2.16].

## What this does and doesn't say

- **The two models disagree more than two runs of the same system do.** Their
  top 20s share 14.5 proteins, against 18.0 for two system seeds, and
  `qf_sum`'s extra picks hold about one hidden member per query that the
  system misses.
- **The contrast is not a forecast of the combiner's gain.** A union holds up
  to 40 picks; a combiner must choose 20, so it keeps the system's unique
  hits (1.54 per query) only if it can tell them apart from `qf_sum`'s (0.99).
  The +1.46 points is room to gain, not an expected gain.
- The combiner needs out-of-fold `qf_sum` scores for its training queries
  (nested cross-fitting), as the team's own combiner did, so `qf_sum` is never
  scored on a query its model trained on.

## Files

`overlap.py`; `out/overlap/checks.json`, `results.json`, `rows.csv` (one row
per query and condition: every pair's overlap and union recall, unique hits,
both models' recall); `data/p29_baseline_scores.npz` (the system's `baseline`
scores copied from P29's 15 score files, which sit too deep in the folder tree
to read directly) with `p29_baseline_scores_sources.json` (each source file's
SHA-256).

---

# Amendment 2: does a third, text-based model add members beyond `qf_sum` + system?

Plan: `OVERLAP_PLAN.md`, amendment 2, fixed before any figure below. No
training. Followed by three **post-hoc** checks, run after the planned results
were seen and labelled as such.

## Decision (by the rule fixed in advance)

**Include `qf_text` in the combiner's nested runs.** Primary contrast **+1.58
points**, 95% interval **[+1.28, +1.85]**, nominal 98% [+1.24, +1.90]. The
post-hoc checks below show this gain is no larger than a random list's, so
the rule's answer and the evidence point in different directions.

## Check

Rescoring the saved checkpoints reproduces every recorded per-query hit count:
0 mismatches for `qf_text` (34.61% hard, 38.78% clean) and for
`qf_text_shuffled` (37.07%, 40.87%), across 2,984 queries × 3 seeds × 2
conditions each.

## Planned results, hard input (746 pathways; pathway means)

| Three-list union | Union recall | Third list's unique hits per query |
| --- | --- | --- |
| Control: `qf_sum` ∪ system ∪ `qf_sum` (next seed) | 49.67% | 0.28 |
| `qf_sum` ∪ system ∪ `qf_text` | 51.25% | 0.78 |
| `qf_sum` ∪ system ∪ `qf_text_shuffled` | 51.19% | 0.83 |
| `qf_sum` ∪ system ∪ `sapbert_sim` | 53.17% | 1.45 |

| Contrast | Points | 95% | Nominal 98% |
| --- | --- | --- | --- |
| **Primary: `qf_text` − control** | **+1.58** | **[+1.28, +1.85]** | [+1.24, +1.90] |
| `qf_text` − `qf_text_shuffled` (names vs model diversity) | +0.05 | [−0.21, +0.32] | [−0.26, +0.36] |
| `sapbert_sim` − control | +3.50 | [+2.64, +4.54] | [+2.53, +4.78] |
| `qf_text_shuffled` − control | +1.52 | [+1.14, +1.95] | [+1.09, +2.03] |

- **The names add nothing.** `qf_text` and the shuffled-name model add the same.
- **`sapbert_sim` on its own scores 38.36% Recall@20 on the team's lists**,
  level with the team's learned rules (38.63%), with no training at all.
- `qf_text` adds over the control in 498 pathways, less in 91, equally in 157.
- **The 10 pathways where `qf_text` adds most** (points over the control, size):
  MAP3K8 (TPL2)-dependent MAPK1/3 activation (+16.7, 16); RNA Polymerase II
  Transcription Initiation And Promoter Clearance (+11.5, 47); Processing of
  Capped Intron-Containing Pre-mRNA (+11.5, 37); Eicosanoids (+10.7, 12);
  SUMOylation of RNA binding proteins (+10.7, 47); Cell-extracellular matrix
  interactions (+10.7, 12); Metabolism of Angiotensinogen to Angiotensins
  (+10.3, 18); Regulation of innate immune responses to cytosolic DNA (+10.2,
  14); Nef mediated downregulation of MHC class I complex cell surface
  expression (+10.0, 10); Synthesis of PIPs at the early endosome membrane
  (+9.9, 16). Mostly small pathways, where one extra member moves recall by 5
  to 10 points.

**Clean input (secondary):** control 53.33%; `qf_text` 55.03%; shuffled
54.87%; `sapbert_sim` 56.98%. Primary contrast +1.70 [+1.34, +2.07]; names vs
shuffled +0.16 [−0.02, +0.35]; `sapbert_sim` − control +3.65 [+2.77, +4.74].

## Post hoc: random lists (not in the plan; run after the results above)

The control in both amendments was a near-copy (another seed of the same
model), which almost any different list beats. So a list of 20 visible listed
candidates drawn at random (seeded per query and seed) was put in the same
place.

| Comparison, hard input | Points | 95% |
| --- | --- | --- |
| Three lists: random third − control | +1.61 | [+1.34, +1.88] |
| Three lists: `qf_text` − random third | −0.04 | [−0.25, +0.20] |
| Three lists: `sapbert_sim` − random third | +1.89 | [+1.17, +2.75] |
| **Two lists (amendment 1): system ∪ random − system ∪ system** | +1.56 | [+1.29, +1.82] |
| **Two lists (amendment 1): `qf_sum` ∪ system − system ∪ random** | **−0.10** | **[−0.41, +0.21]** |

Clean input agrees (two lists: `qf_sum` ∪ system − system ∪ random −0.03
[−0.31, +0.26]; three lists: `qf_text` − random −0.12 [−0.35, +0.12]).

**Reading.** On union recall, `qf_sum`'s and `qf_text`'s extra picks find
hidden members no more often than random listed candidates do. Both
amendments' "go" decisions rest on a contrast that this measure gives to any
list that differs from the reference. Only `sapbert_sim` beats a random list.

## Post hoc: fixed rank averages (no training)

Equal-weight average of ranks within each query's visible list; lower first,
ties by `kg.tie`. Hard input:

| | Recall@20 | − system |
| --- | --- | --- |
| System alone | 45.68% | |
| System + `qf_sum` | 45.07% | −0.62 [−0.95, −0.31] |
| System + `sapbert_sim` | 43.66% | −2.02 [−2.89, −1.19] |
| System + `qf_sum` + `sapbert_sim` | 44.83% | −0.85 [−1.44, −0.28] |

Clean input: −0.53, −2.14 and −0.87. A learned combiner can weight the
sources better than an equal average, so this does not rule one out, but it
shows there is no easy gain to collect.

## Files

`overlap2.py`, `overlap2_random.py`, `overlap1_random.py`,
`fusion_posthoc.py`; in `out/overlap/`: `checks_text.json`,
`results_text.json`, `rows_text.csv`, and the post-hoc `results_*_posthoc.json`
and `rows_*_posthoc.csv`.

---

# Amendment 3 (POST HOC): per-pick member rates, and a cross-fitted learned combiner

Plan: `OVERLAP_PLAN.md`, amendment 3, written after amendment 2's results and
post-hoc checks were seen, and before anything below was computed.

**Correction to the section above.** The random-list comparison there was
confounded by list size: a random 20 adds about 16 new proteins to the
system's top 20, `qf_sum` about 5.5. Its conclusion, that `qf_sum`'s extra picks
are no better than random, was wrong. Per pick, they are about three times
better (below).

## Verdict

- **The learned combiner does not gain from `qf_sum`:** +0.04 points over the
  system alone, 95% interval [−0.06, +0.15]. By the reading fixed in amendment 3
  (the team's P25 rule) it does not gain, so **the nested runs (option 1) are
  not worth doing.**
- **Why:** `qf_sum`'s new picks are members 17.9% of the time, three times a
  random pick (6.0%), but less often than the candidates the system already
  ranks just outside its top 20 (21.3%).
- **Protein names do add, through the combiner:** +0.78 [+0.43, +1.13]. That is
  below the team's 1.0-point bar, with its interval above zero, and it uses
  information from outside the graph.

## 1. Size-matched member rates (no training)

Pooled over all queries and three seeds; group-bootstrap intervals of the
pooled ratio. Hard input:

| New picks from | Mean k per query | (a) new picks | (b) system ranks 21 to 20+k | (c) random outside the system's top 20 |
| --- | --- | --- | --- | --- |
| `qf_sum` | 5.5 | **17.9%** [11.1, 26.4] | **21.3%** [14.0, 29.9] | 6.0% [4.3, 7.9] |
| `sapbert_sim` | 9.9 | 19.2% [11.3, 29.4] | 19.5% [12.5, 28.3] | 5.9% [4.1, 8.0] |

| Contrast, hard input (points per pick) | Estimate | 95% | Nominal 98% |
| --- | --- | --- | --- |
| `qf_sum` new picks − system's next ranks (a − b) | **−3.3** | [−4.7, −2.1] | [−4.9, −2.0] |
| `qf_sum` new picks − random (a − c) | +11.9 | [+6.6, +18.6] | |
| `sapbert_sim` new picks − system's next ranks | −0.3 | [−1.9, +1.3] | [−2.2, +1.6] |
| `sapbert_sim` new picks − random | +13.3 | [+7.2, +21.5] | |

(a) split by the pick's own rank, hard input:

| Rank in the source's top 20 | `qf_sum` new picks | `sapbert_sim` new picks |
| --- | --- | --- |
| 1–5 | 22.1% (2,895 picks) | 29.8% (12,457) |
| 6–10 | 17.6% (8,317) | 21.4% (19,747) |
| 11–20 | 17.7% (38,248) | 16.0% (56,013) |

Clean input agrees: `qf_sum` a − b −2.3 [−3.7, −1.2]; `sapbert_sim` a − b −0.0
[−1.6, +1.5].

- Only `qf_sum`'s top-5 new picks reach the system's own next candidates (22.1%
  against 21.3%), and they are few (about one per query).
- `sapbert_sim`'s top-5 new picks are members 29.8% of the time, above the
  system's next candidates. That is where its combiner gain comes from.

## 2. Cross-fitted learned combiner (the team's `fusion.py`, unchanged)

Fitted for each fold and seed on the other four folds' hard queries, using the
existing out-of-fold scores. Recall@20 on the ~115-candidate lists:

| Arm | Hard input | Clean input | Per seed, hard (11 / 17 / 31) |
| --- | --- | --- | --- |
| System alone | 45.68% | 49.19% | 45.70 / 45.65 / 45.71 |
| `comb_sys` (control: system through the combiner) | 45.69% | 49.20% | 45.70 / 45.65 / 45.71 |
| `comb_sys_qf` (system + `qf_sum`) | 45.73% | 49.25% | 45.70 / 45.71 / 45.78 |
| `comb_sys_qf_sim` (+ `sapbert_sim`; outside-graph) | **46.47%** | **49.99%** | 46.55 / 46.39 / 46.46 |

| Contrast, hard input | Points | 95% | Nominal 98% |
| --- | --- | --- | --- |
| **`comb_sys_qf` − system** | **+0.04** | **[−0.06, +0.15]** | [−0.08, +0.17] |
| `comb_sys_qf` − `comb_sys` | +0.04 | [−0.06, +0.15] | [−0.07, +0.17] |
| `comb_sys` − system | +0.00 | [−0.01, +0.02] | |
| `comb_sys_qf_sim` − system | +0.78 | [+0.43, +1.13] | [+0.38, +1.20] |
| `comb_sys_qf_sim` − `comb_sys_qf` | +0.74 | [+0.40, +1.07] | [+0.35, +1.13] |

Clean input: `comb_sys_qf` − system +0.07 [−0.03, +0.16]; `comb_sys_qf_sim` −
system +0.81 [+0.44, +1.19].

**Caveats.** Each training query's system and `qf_sum` scores come from models
fitted on folds that include the evaluation fold (the P25 second-order
dependence); P26 found full nesting left P25's fusion gain essentially
unchanged (+0.89 against +0.85). `sapbert_sim` has no training, so the caveat
does not touch its own scores. 46.47% is on the ~115-candidate list; the team's
46.14% uses the 256-candidate list, so the two are not like for like.

## Files

`amend3.py`; in `out/overlap/`: `rows_size_matched_posthoc.csv`,
`rows_combiner_posthoc.csv`, `results_amend3_posthoc.json`.
