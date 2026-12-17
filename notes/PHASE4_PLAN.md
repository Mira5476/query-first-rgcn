# Phase 4: DepMap co-essentiality and co-expression. Plan, fixed before computing

Written 6 December 2026, 05:40, at the user's request, alongside Phase 3c and independent of it. Every earlier result was visible when it was written (`SUMMARY.md`, `SYSTEMATIC_RESULTS.md`, `AUDIT_DUPLICATES.md`). It runs on CPU with no training. Results go in `PHASE4_RESULTS.md`.

## Split roles (as before)

- **Inner validation slices:** not needed, because nothing is tuned (every choice below is fixed now).
- **Cross-fitted held-out folds:** used only for the gated screen, the combiner arms and the realism split.
- **The 134 development and 125 reserved pathways:** untouched.

## Data (outside the graph)

Both files are in `~/evidenceDrop/data/external/` on the Mac (`.DS_Store` ignored):

| File | Rows × columns | SHA-256 | Release |
|---|---|---|---|
| `CRISPRGeneEffect.csv` | 1,361 models × 18,434 genes | `1e0c4929…a7504ee` | 26Q3, as stated by the user |
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | 1,684 models × 19,205 genes | `e0326e16…dbcc47` | 26Q3, as stated by the user |

- **Release:** neither file records its release. Rows are DepMap model IDs (ACH-…), one row per model. The expression file's name is the one DepMap used before 2025; since 25Q2 the downloads have been named like `OmicsExpressionTPMLogp1HumanAllGenes.csv`. So the user is asked to confirm that this expression file is from 26Q3. Nothing below depends on the release label.
- **Information source:** all DepMap data is **information from outside the graph**, and every arm using it is labelled.
- **Mapping:** each column "SYMBOL (EntrezID)" is mapped by its Entrez ID to the team's proteins through `pathway_task/data/protein_index_to_id.csv`.
- **Coverage reported:** coverage of the 10,849 proteins for each file and for both (the user's check: 10,569 CRISPR, 10,783 expression, 10,559 both), plus the number of Entrez IDs appearing in more than one column, if any.
- **Preparation:** to fit the transfer limits, the mapped columns are extracted on the Mac into float32 matrices (missing values kept), and each matrix's SHA-256 is recorded.

## Two scores (no training, fixed now)

- **The scores:**
  - **`coess`:** Pearson correlation of two genes' CRISPR gene-effect profiles across cell lines.
  - **`coexp`:** Pearson correlation of their expression profiles (log TPM + 1) across cell lines.
- **Computing the correlations:**
  - each is computed over the cell lines where both genes have a value (pairwise complete);
  - a pair with fewer than 100 shared lines, or with no variance in either gene, has no correlation.
- **Candidate score:** for candidate c, take its correlation with each of the 5 inputs, counting a missing correlation as 0 (an input without data, for example). **The score is the mean of the four highest of the five.** That makes it robust to the one wrong input.
- **Missing data:** candidates without data score 0, and every combiner also gets their **0/1 "has data"** input.
- **Lists:** the candidates are those on the team's P31 system-B 256-candidate lists, for the 2,984 held-out queries per condition and seeds 11, 17 and 31. These are taken from the names cache, deduplicated (`AUDIT_DUPLICATES.md`).

## Screen (as in the systematic screen)

- **Inputs:** each held-out hard query, each seed, and the system's ranking for that seed (ties by `kg.tie`).
- **Novel picks:** the score's top-20 candidates **that have data** and are not in the system's top 20. Their number is k. This is the analogue of the earlier "firing picks". Candidates without data score 0, so they rarely reach a top 20.
- **Compared:**
  - (a) those k picks;
  - (b) **the system's ranks 21 to 20+k** for that query;
  - (c) k random listed candidates outside the system's top 20 (seed [783, pathway, draw, seed, score index]).
- **Member rate per pick:** total members ÷ total picks, pooled across queries and seeds, with the team's group bootstrap of the ratio (5,000 resamples over overlap groups, seed 20261119). 95% and nominal 98% intervals are reported.
- **Also reported:** the number of query-seeds with k = 0, the share with k ≥ 1, and mean k.
- **Secondary (labelled):** the literal top 20 (including candidates without data), and clean input.
- **Gate, fixed now:** a score goes into a combiner arm **only if its novel picks beat the system's next ranks, with the 95% lower end of (a − b) above zero**, on hard input.

## Combiner (only for scores that pass)

- **Recipe:** the team's P25 recipe (`fusion.py` unchanged) through `combiner_guard.py` (each (query, seed) once), with 2 torch threads.
- **Cross-fitting, as before:** for fold k and seed s, fitted on the other four folds' hard queries and applied to fold k's hard and clean queries.
- **Arms:** every passing score enters together with its "has data" flag:
  - **system + score(s)**;
  - **system + `sapbert_sim` + score(s)**, where `sapbert_sim` is outside-graph information (gene-symbol names).
  - If both scores pass, the single-score arms are reported as well, as secondary.
- **Controls:** `comb_sys` and system + `sapbert_sim`, rerun. They should equal the corrected names test (`names256_dedup.py`) row for row.
- **Adoption, the team's rule:** each arm − system, hard input, paired by query, team's group bootstrap.
  - **Adopt** if the gain is at least **+1.0** with the **95% lower end above zero**;
  - **"positive, below threshold"** if the interval is above zero but the gain is under 1.0;
  - "no gain shown" if the interval includes zero;
  - "a loss" if it lies below zero.
- **Clean safeguard:** arm − system on clean input. A 95% interval entirely below zero is flagged as a loss.
- **Also reported:** (system + `sapbert_sim` + score) − (system + `sapbert_sim`), the increment beyond the names.
- **Fold-leak caveat (as before):** each training query's system scores come from models fitted on folds that include the evaluation fold. In the team's P26 check, full nesting left the comparable fusion gain essentially unchanged. The DepMap scores involve no training.

## Realism: does a gain hold for little-studied members?

**For every arm whose hard gain over the system has its 95% lower end above zero** (and, as a labelled reference, the names control system + `sapbert_sim`):
- **Thirds:** each held-out hard query's hidden members (recorded members minus the six excluded proteins) are split into thirds by **interaction count**, their number of interaction partners in the team's graph. The tertile cut points are computed over all hidden-member occurrences of the 2,984 hard queries and reported, with the count in each third.
- **Gain per third:** (members in the arm's top 20 − members in the system's top 20) ÷ all hidden members in that third, pooled over queries and seeds. This uses the team's group bootstrap of the pooled ratio.
- **"Holds in the least-studied third"** means the gain there has its **95% lower end above zero**.

## If a score passes

It is **noted as a candidate stage-2 input for Phase 3c**, but not added to Phase 3c.

## Checks

- **Coverage:** recomputed and compared with the user's counts.
- **System:** reproduces 46.14% hard and 49.75% clean from the deduplicated cache, and the guard confirms each (query, seed) appears once.
- **Correlations:** the vectorised pairwise-complete correlation equals `numpy.corrcoef` on the shared lines for a sample of pairs.
- **Combiner:** the controls equal the corrected names test.
