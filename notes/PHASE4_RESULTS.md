# Phase 4: DepMap co-essentiality and co-expression. Results

6 December 2026, 06:00. Plan: `PHASE4_PLAN.md`, fixed before computing. It ran on CPU with no training.

The held-out folds were used only for the screen. The 134 development and 125 reserved pathways were not touched. **Both scores use information from outside the graph (DepMap).**

## Verdict

**Neither score passes the screen, so neither enters a combiner arm.** No combiner, realism split or Phase 3c note follows (per the plan, they apply only to passing scores).

On hard input, both scores' novel picks are members about half as often as the system's next ranks:

| Score (hard input) | Novel picks: member rate | System's ranks 21 to 20+k | **Picks − next ranks** [95%] (nominal 98%) | Random picks | Picks − random [95%] | Mean k |
|---|---|---|---|---|---|---|
| `coess` (CRISPR gene effect) | 8.94% | 18.19% | **−9.25 [−13.37, −6.27]** (−14.19, −6.03) | 3.44% | +5.49 [+2.40, +8.98] | 16.07 |
| `coexp` (expression) | 7.45% | 18.28% | **−10.83 [−14.94, −7.27]** (−15.82, −6.88) | 3.46% | +3.99 [+1.71, +6.99] | 16.76 |

- **Better than random, not better than the system:** both scores pick members 2 to 3 times as often as random listed candidates do.
- **Little overlap with the system:** about 16 of each score's top 20 are novel (outside the system's top 20) on every query, and k ≥ 1 on all 8,952 query-seeds. So as rankers they overlap little with the system and are much weaker than its next ranks.
- **Secondary versions agree:**
  - Clean input: `coess` −8.97 [−12.56, −6.10], `coexp` −10.99 [−14.61, −7.58].
  - The literal top 20 gives the same picks, because no candidate without data reached a top 20. Only the random draw differs.

## Data

| File | Rows × columns | SHA-256 | Release |
|---|---|---|---|
| `CRISPRGeneEffect.csv` | 1,361 models × 18,434 genes | `1e0c492944a7297c0eda179081a1e81a1cfe41a97628facd7eddbdda1a7504ee` | 26Q3, as stated by the user |
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | 1,684 models × 19,205 genes | `e0326e16eb23bea1be980fce315acb36b224dedd7af6b47e0ba37e7747dbcc47` | 26Q3, as stated by the user |

- **Release check:** neither file records its release. Rows are DepMap model IDs (ACH-…), unique.
  - The expression file's name is the one DepMap used before 2025. Since 25Q2 the downloads have been named like `OmicsExpressionTPMLogp1HumanAllGenes.csv`, so **please confirm the expression file is from 26Q3**.
  - The result doesn't depend on the label.
- **Mapping:** every column carried an Entrez ID, and none appeared in two columns. Missing values: 2.1% of the CRISPR matrix and none of the expression matrix.
- **Coverage of the team's 10,849 proteins:** CRISPR 10,569; expression 10,783; both 10,559; either 10,793. This equals the user's check.
- **Prepared matrices:** extracted on the Mac (`phase4_prep.py`). SHA-256 values: `dccb716d…` (CRISPR) and `3adc6ba3…` (expression), recorded in `data/depmap/prep.json`.

## Checks

- **Query table:** the deduplicated cache reproduces the system's 46.14% hard and 49.75% clean, and the guard confirms each (query, seed) appears once.
- **Correlations:** the vectorised pairwise-complete correlation equals `numpy.corrcoef` on the shared lines for 50 of 50 sampled pairs.

## Files

- **Code:** `phase4_prep.py` (on the Mac), `phase4.py`.
- **`out/phase4/`:** `results.json`, `screen_rows.csv`, `run.log`.
- **On the Mac:** `data/depmap/prep.json`, with the matrices beside it.
