# What is the name signal? Plan, fixed before computing (no training)

Written 4 December 2026, 18:25. The user has confirmed protein names are
allowed. Taken with every earlier result visible, including amendment 3's
`comb_sys_qf_sim` − system = +0.78 [+0.43, +1.13] (hard). Exploratory. The
team's exact queries and ~115-candidate lists; matched seeds 11, 17, 31.

## a. A symbol-prefix rule

- **Prefix:** the letters before the first digit of the protein's gene symbol
  (`node_names.csv`), upper-cased; a symbol with no digit is its own prefix.
  Examples: SLC15A1 → SLC, EIF3I → EIF, PI4KA → PI. All 10,849 proteins have a
  symbol and a non-empty prefix.
- **Score:** the number of the five inputs sharing the candidate's prefix.
  Top 20 by score, ties by `kg.tie`.
- **Combiner arm `comb_sys_qf_prefix`:** amendment 3's recipe (the team's
  `fusion.py`, cross-fitted on the other four folds' hard queries, seed s) with
  the prefix score in place of `sapbert_sim`.
- **Reported:** `comb_sys_qf_prefix` − system and − `comb_sys_qf`; **the share of
  the +0.78 it reproduces**, (`comb_sys_qf_prefix` − system) ÷ (`comb_sys_qf_sim`
  − system), with a group-bootstrap interval of that ratio; and
  `comb_sys_qf_sim` − `comb_sys_qf_prefix` (does SapBERT add beyond prefixes?).
  Team bootstrap (5,000 resamples over overlap groups, seed 20261119), 95% and
  nominal 98%. Hard primary, clean secondary.
- Also the prefix rule's own Recall@20.

## b. Placeholder names

- **Placeholder:** a symbol matching C\*orf\*, FAM + digit, KIAA + digit or
  LOC + digit. **Only 19 of the 10,849 pathway proteins have one** (counted from
  the names before any result), so this split can only be descriptive.
- **Reported:** `sapbert_sim`'s new hits (hidden members in its top 20 but not in
  the system's top 20, matched seeds), split by placeholder or not, with counts;
  the placeholder share of all hidden members as the base rate.

The cached `sapbert_sim` scores, `qf_sum` checkpoints and the system's P29
scores are used as in amendment 3. Results go in `NAMES_RESULTS.md`.
