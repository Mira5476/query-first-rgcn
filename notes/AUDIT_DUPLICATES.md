# Duplicate-query audit of every combiner result

6 December 2026. This audit was prompted by the systematic screen's finding (`SYSTEMATIC_PLAN.md`, amendment 1) that the names test on the 256 lists fitted its combiners on every query four times.

**What was checked.** Every script that fits the team's combiner fits on, and scores, entries of a single query table. So a repeated query shows up as a repeated (arm or score, seed, condition, pathway, draw) key in the script's saved per-query rows. In addition:
- **Parity part 1** fits on separately built nested rows, which were checked directly.
- **The ~115-candidate row caches** that the other tables were built from were checked too.

Code: `audit_dups.py`; output: `out/audit/audit.json`.

## Results

| Result (record) | Script | Query table | Queries per seed and condition | Duplicates? | Reported numbers change? |
|---|---|---|---|---|---|
| Amendment 3: size-matched screen and combiner arms (`OVERLAP_RESULTS.md`, third heading) | `amend3.py` | ~115 row caches | 2,984 (35,808 and 71,616 rows, every key once) | **No** | **No** |
| Parity part 1: gate (rules-only combiner) and arm A, `qf_sum_40` + rules (`PARITY_RESULTS.md` §1) | `parity1.py` | nested rows rebuilt per held set | 2,984 (8,952 and 17,904 rows, every key once); nested training rows: 2,456 / 2,384 / 2,512 / 2,440 / 2,144 per outer fold, 0 repeated | **No** | **No** |
| Parity part 2: system + `qf_sum_40` (`PARITY_RESULTS.md` §2) | `parity2.py` | ~115 row caches | 2,984 (53,712 rows, every key once) | **No** | **No** |
| Names arms on the ~115 lists (`NAMES_RESULTS.md`) | `names.py` | ~115 row caches | 2,984 (71,616 rows, every key once) | **No** | **No** |
| **Names test on the 256 lists (`NAMES256_RESULTS.md`)** | `names256.py` | its own cache of P31 inputs | 2,984 unique, **each present 4 times** (358,080 rows for 89,520 keys) | **Yes** | **Yes**: corrected in `NAMES256_RESULTS.md`. Primary B − system +0.93 → **+0.85 [+0.37, +1.36]**, verdict unchanged (positive, below the team's threshold) |
| Systematic screen: screen and combiner controls (`SYSTEMATIC_RESULTS.md`) | `systematic.py` | the names-256 cache, **deduplicated before any result** | 2,984 (107,424 and 53,712 rows, every key once) | The input had them; **removed before computing** (amendment 1) | **No** (already computed without duplicates) |

The ~115-candidate row caches (all five folds, every part) contain each (pathway, draw) exactly once: 0 repeats in 17,904 rows.

## Cause

`names256.py` built its per-fold pathway list from `training_queries()`, which returns each pathway once per draw. It then looped over the draws again, so every query entered the table four times. No other script built its table that way. The line is now fixed in `names256.py`, and a comment marks the change.

## Guard added to the shared combiner code

- **`combiner_guard.py`** wraps the team's `fusion.fit`, which itself is unchanged.
  - Before fitting, `combiner_guard.fit(blocks, keys, seed, ...)` checks that there is one key per training block and **that no (query, seed) key repeats**, where a query is (condition, pathway, draw). It raises otherwise.
- **Callers:** every combiner script now calls it in place of `fusion.fit`: `amend3.py`, `names.py`, `names256.py`, `parity1.py` (both fits), `parity2.py`, `systematic.py`, and the corrected rerun `names256_dedup.py`.
  - The change only adds the check. The data and arguments passed to `fusion.fit` are the same, so the recorded results of the scripts without duplicates are unaffected.
- **Tested:** on the duplicated names-256 cache it raises ("2456 (query, seed) keys repeated among 2456 training queries, e.g. ('hard', 62363, 20, 11) x4"), and on the deduplicated set it passes.
