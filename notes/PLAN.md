# Pathway task with the EvidenceDrop R-GCN: plan, fixed before anything trains

Written 3 December 2026, before any training run or any result of this task
existed. Exploratory and separate from EvidenceDrop: nothing under `src/`,
`run.py`, `configs/`, `scripts/investigate/`, `reports/` or `results/` is
touched, and the locked base results stay locked.

## The question (from the Traceable Graph Evidence slides)

Can a graph neural network rank the right nodes when one of its inputs is
wrong, and can we verify the evidence behind each answer? Here the network
is EvidenceDrop's own architecture instead of MOTIF.

## Data

- `data/kg.csv` (SHA-256 `0a5a010f…`, pinned in `configs/default.yaml`),
  filtered to `protein_protein`, `molfunc_protein` and `pathway_protein`:
  `data/pathway_subgraph.csv`, 866,502 rows, SHA-256 `e948e2eb…`.
- Population, matching the slides' counts exactly (checked before this plan):
  10,849 proteins with at least one pathway membership, 171,815 interacting
  pairs among them, 48,837 protein–function links (4,132 functions), 2,020
  pathways, of which 1,005 have 10 to 100 members (the targets).

## Protocol (rebuilt from the slides' description, not the team's files)

- **Overlap.** Jaccard of member sets over all 2,020 pathways. Targets are
  grouped by connected components of Jaccard ≥ 0.5 among targets.
- **Reserve.** About 125 target pathways, as whole groups drawn with seed 42,
  are set aside and never opened.
- **Folds.** The rest are split into 5 folds by whole groups (seed 42). Each
  fold's training targets give up 15% of their groups as an inner validation
  slice, used only to choose the checkpoint.
- **Leakage control.** In each fold's graph, the membership edges of every
  test-fold and slice target are removed, and so are those of every pathway
  (of all 2,020) overlapping one of them at Jaccard ≥ 0.5.
- **Queries.** For each target, 4 draws (seeded, written to a file before
  training): 4 random members plus 1 decoy. The decoy is a non-member that
  matches a randomly chosen query member on PPI-degree bin and
  function-count bin (bins widen only if no protein matches). Hidden members
  are the other members. A clean query (5 true members) is drawn too, 4 per
  target.
- **Candidates.** Every in-scope protein except the 5 query proteins (10,844;
  the slides say 10,843, a difference noted, not resolved).

## Model: EvidenceDrop's architecture, unchanged in kind

- Encoder: two-layer R-GCN, 64 dimensions, relation-wise mean with a self
  transformation, ReLU between layers, trainable entity embeddings plus a
  type embedding. The layer code is copied from `src/model.py`; the only
  addition is an optional edge weight, used only by the deletion test and
  tested to reproduce the original exactly when absent.
- Relations: PPI (one relation, both directions), function→protein,
  protein→function, pathway→protein, protein→pathway.
- Decoder: DistMult with one learned weight vector. A query's score for a
  candidate is the mean of its five DistMult scores, which is DistMult
  against the mean query vector.
- **Secondary reading, inference only, fixed now:** drop the query member
  least consistent with the other four (lowest mean DistMult score with
  them), then score with four. Report how often the dropped member is the
  decoy (chance 20%).

## Training

- Pairwise loss `softplus(s_neg − s_pos)`, averaged per pathway, then over
  pathways. Positives: a training target's hidden members for a fresh
  corrupted query (4 members + matched decoy). Negatives: 5 per positive,
  uniform over in-scope non-members, excluding the query.
- Each step: 64 training targets. Their membership edges, and those of
  pathways overlapping them at Jaccard ≥ 0.5, are removed from the message
  graph for that step, so a target never reveals its own members.
- AdamW, learning rate 0.001, weight decay 0.0001 (EvidenceDrop's values).
  One thread count for every run.
- Fixed step budget with no early stopping. The budget is set from a timed
  probe so that all runs together take about 45 minutes or less, and is
  recorded before the first real run.
- Validation every 50 steps and at the final step on the fold's inner slice:
  Recall@20 with one wrong input. Keep the best check, earliest on a tie.
- Seeds 11, 22, 33 on all 5 folds if the time estimate allows; otherwise
  seed 11 first and the user decides on the rest.

## Baselines (from each fold's graph, no training)

- **Chance:** 20 / 10,844.
- **Popularity:** a protein's number of pathway memberships in the fold graph.
- **Network propagation:** random walk with restart on the PPI graph from the
  5 query proteins, restart 0.5, 50 iterations.
- **Co-membership:** for each candidate, the number of (query member,
  pathway) pairs it shares in the fold graph.
- **Two rules fused by rank:** the mean of propagation's and co-membership's
  ranks.

## Scoring

- **Primary:** Recall@20 with one wrong input = hidden members in the top 20
  ÷ hidden members, averaged over a pathway's 4 draws, then over pathways.
- **Beside it:** Recall@20 with no wrong input; the attainable maximum (mean
  of min(20, hidden) ÷ hidden); chance.
- 95% intervals by bootstrap over overlap groups, 10,000 draws, seed 2026,
  pooled over the 5 held-out folds; per-fold values reported.
- Ties are credited in expectation.

## Verifying the evidence: the deletion test

- Run on seed 11's chosen checkpoints, draw 0 of every held-out query, one
  correct top-20 hit per query chosen with a fixed seed.
- **Cited records:** every message record is given a weight of 1. A record's
  attribution is the gradient of the candidate's score with respect to its
  weight, summed over its two directions. The three records with the
  largest positive attribution are the cited records.
- **Comparable records:** for each cited record, one record of the same
  relation that touches the same side of the computation (the candidate's
  two-hop neighbourhood or the query's), not cited, drawn with a fixed seed.
- Delete the three cited records, re-encode, re-rank, and record whether the
  hit leaves the top 20. Separately, do the same with the three comparable
  records. Report both shares, their difference, and a 95% interval over
  overlap groups.

## What this can and cannot show

- It answers the slides' question for this architecture on a rebuilt
  protocol: same rules and same population, not the same pathway draws, so
  comparisons with the slides' numbers are approximate.
- Attribution by gradient is a first-order estimate. The deletion test is
  what checks it.
- Recall is measured against recorded memberships; an unrecorded true member
  counts as a miss.
