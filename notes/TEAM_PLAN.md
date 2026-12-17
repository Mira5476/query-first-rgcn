# The R-GCN on the team's exact protocol: plan, fixed before it trains

Written 4 December 2026, about 01:30, after the user put the team repository in
`GroupWork/csci-5922-project/` and before this run trained anything. It is
taken with this task's own seed-11 results visible (`RESULTS.md`).

## Why

`RESULTS.md` compares the R-GCN with the slides only roughly: same rules, but
different pathways, folds and query draws. The team's code fixes all three, so
the R-GCN can be scored on the identical 746 pathways and 5,968 queries and
compared with the team's recorded per-query results, pathway by pathway.

## The team's protocol, used unchanged

- `pathway_completion/data.py` and `config.py`, copied byte for byte, build
  the graph, overlap groups, splits, folds and queries. Checked before this
  plan: the rebuilt split gives the 746 training pathways, and every pathway's
  fold and group equal those in `results/recorded/crossval_strict_rows.csv.gz`.
- Queries: `make_query(kg, u, draw, kind)` for draws 20 to 23, `hard` (one
  member replaced by a matched non-member) and `clean`.
- Candidates: the 10,849 proteins minus the query's 6 excluded proteins (the
  5 drawn members and the substitute): 10,843. Hidden members: size − 5.
- Recall@20 over every candidate, ties broken by the team's fixed key
  (`kg.tie`), as `evaluate.recall_at_k` does.
- Strict rule: every membership of the held-out fold is deleted before
  anything is computed for it. Only training pathways' memberships ever enter
  the graph, as in the team's code.

## The R-GCN, as in `PLAN.md`

- Same architecture, loss, optimiser, batch (64 pathways), 5 negatives,
  1,950 steps, 2 threads, seed 11, validation every 50 steps, best check kept.
- Graph: the 10,849 proteins, their 171,815 interactions and 48,837 function
  links (`kg.P`, `kg.G`), and memberships of training pathways only.
- Each step masks the whole overlap group of every pathway in the batch (the
  team's `masked_membership` rule).
- Training queries come from `make_query(..., "hard")` with fresh draw
  numbers (1,000 and up, seeded), so decoys follow the team's matching rule.
  Positives are the members not among the 5 drawn.
- Inner slice: 15% of the fold's training overlap groups (seed `[42, 2, k]`),
  scored on draws 20 to 23, hard input. Its memberships are removed from the
  graph used for training and validation.
- **Held-out scoring graph:** every training membership except the held-out
  fold's, which is the information the team's models had.

## Reported

- R-GCN Recall@20, hard and clean, beside the team's recorded arms on the same
  queries: `rules_only`, `motif_alone`, `motif_rules`, `motif_rules_evidence`
  and `motif_rules_evidence_256`. Recorded arms are averaged over their three
  seeds; the R-GCN has one.
- Paired differences per pathway (mean over draws), with the team's own
  bootstrap (`evaluate.interval`: 5,000 resamples over overlap groups, seed
  20261119).
- The drop-the-odd-one reading and how often it drops the substitute.
- The recorded arms' levels are recomputed from the rows first and must equal
  the README's (38.63, 43.66, 44.65, 45.68, 46.14; clean 48.66, 49.19,
  49.75), or this stops.
