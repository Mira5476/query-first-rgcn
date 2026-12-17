# The query-first R-GCN, with and without SapBERT: plan, fixed before it trains

Written 4 December 2026, about 04:15, before anything here trains. Taken with
the earlier R-GCN results visible (`RESULTS.md`), including its team-protocol
score (7.7%). Exploratory.

## What reading the team's code changed

The team's MOTIF never ranks all 10,843 proteins. For each query, its two
rules (vote and walk, `retrieval.py`) pick a candidate list of about 115
proteins (the top 64 by each rule, merged), and MOTIF reorders that list on a
small local graph around it (`backbone.query_graph`). Its training negatives
are the listed non-members, which are hard ones. The earlier R-GCN ranked
every protein and trained against random ones. So part of the 36-point gap
belongs to the list, not the network.

## Arms (same queries, lists and local graphs as the team's MOTIF)

| Arm | What it is |
| --- | --- |
| `rgcn_on_list` | The existing team-protocol R-GCN checkpoints (seed 11), rescored on the team's candidate list. No training. Separates the list's share of the gap from the network's. |
| `qf` | **Query-first R-GCN.** Every node starts at zero except an anonymous query node attached to the five inputs, which starts at a learned vector, added again at every layer. No per-node vectors. Six layers of EvidenceDrop's R-GCN layer (self transformation plus relation-wise mean per relation), each with a residual connection and layer normalisation so six layers train stably. A two-layer head scores each listed candidate. |
| `qf_text` | `qf`, plus each protein's frozen SapBERT name vector (the cached EvidenceDrop matrix, L2-normalised, CLS) through a trainable 768-to-64 projection, added to that protein's starting state. Functions and pathways carry no text. The cache covers 10,288 of the 10,849 proteins; the other 561 (not in EvidenceDrop's protein set) get a zero vector, since the model can't be downloaded here. |
| `qf_text_shuffled` | `qf_text` with the SapBERT rows shuffled among the 10,288 covered proteins (seed 99), so each protein gets another protein's name and the missing ones stay zero. The control for "any extra input helps". |

## Graph, queries and scoring: the team's, unchanged

- `data.py`, `config.py` and `retrieval.py` imported byte for byte.
- For every query, `m = kg.masked_membership(u, held=(k,))`, the candidate list
  `retrieve(...)["pool"]`, and the local graph rebuilt from
  `backbone.query_graph`'s recipe: query node, the five inputs and the listed
  candidates, their function terms, and the training pathways they belong to
  under `m`. Relations: membership (which also attaches the query node),
  interaction and function, each with an inverse (6 relations).
- Draws 20 to 23. Hard input for training, validation and held-out scoring;
  clean input for held-out scoring as well.
- Recall@20 by the team's `recall_at_k`: listed visible candidates, ties broken
  by `kg.tie`, divided by all hidden members (size − 5).

## Training (every trained arm alike)

- For held-out fold k, training queries are the other folds' pathways, minus an
  inner slice of 15% of their overlap groups (seed `[42, 2, k]`).
- Pairwise loss, as the team's: every listed member above every listed
  non-member, `softplus`, averaged per query. AdamW, learning rate 0.001,
  weight decay 0.0001, gradient clipping 1.0, batches of 32 query graphs.
- 20 epochs; each epoch is one pass over one draw's training queries, cycling
  through draws 20 to 23. Validation after every epoch on the slice (hard
  input); the best epoch is kept, earliest on a tie.
- Seeds 11, 17 and 31 (the team's), if all 45 runs fit in about 90 minutes by
  a timed probe; otherwise seed 11 for every arm first.

## Reported

- Each arm's Recall@20, hard and clean, beside the team's recorded
  `rules_only`, `motif_alone` and `motif_rules`, all on identical queries.
- Paired differences, the team's bootstrap: `qf − rgcn_on_list` (what starting
  from the query adds), `qf − motif_alone` (what remains of the gap),
  `qf_text − qf` and `qf_text − qf_text_shuffled` (what SapBERT names add, and
  whether it is the names).

## Leak note for the text arms

SapBERT was pretrained on biomedical name synonyms. Gene symbols share family
prefixes (for example ribosomal or proteasome subunits), and those correlate
with pathways. That is real information in the names, not leakage of the
held-out records, but it is information the graph-only arms do not get, and
the write-up says so.
