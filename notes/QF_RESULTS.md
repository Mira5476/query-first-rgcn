# The query-first R-GCN, with and without SapBERT: results

4 December 2026. Exploratory. The plan is `QF_PLAN.md`, fixed before training.
Every number here is on the team's exact 2,984 hard queries (746 pathways ×
draws 20 to 23) and the same number of clean ones, with the team's candidate
lists, local graphs and scoring, beside the team's recorded results for the
same queries. Intervals use the team's bootstrap (5,000 resamples over overlap
groups, seed 20261119).

## Headline

**Starting from the query closes most of the gap.** The query-first R-GCN
reaches 39.5% Recall@20 with one wrong input, against 19.0% for the earlier
R-GCN on the same candidate lists. It is now 4.1 points below fine-tuned MOTIF
(43.7%) and level with the team's learned rules (38.6%). The three seeds agree
within 0.15 points.

**SapBERT names make it worse.** Adding each protein's SapBERT name vector
lowers the score to 34.6%. That is below even the control that gives each
protein another protein's name (37.1%).

## Where the 36-point gap went (hard input)

| Step | Recall@20 | Change |
| --- | --- | --- |
| Earlier R-GCN, ranking all 10,843 proteins | 7.7% | |
| Same model, reordering the team's ~115-protein list | 19.0% | +11.3 (the list) |
| Query-first R-GCN on that list | 39.5% | +20.5 (starting from the query) |
| Team: fine-tuned MOTIF alone | 43.7% | +4.1 still to go |
| Team: MOTIF + rules | 44.7% | |
| Team: full system | 46.1% | |

## Levels

| Arm | Hard input | Clean input | Per seed, hard (11 / 17 / 31) |
| --- | --- | --- | --- |
| Team: MOTIF + rules | 44.65% [40.84, 48.75] | 48.66% [44.63, 52.86] | 44.66 / 44.62 / 44.68 |
| Team: MOTIF alone | 43.66% [39.97, 47.70] | | 43.68 / 43.58 / 43.73 |
| **Query-first R-GCN (`qf`)** | **39.54% [36.43, 42.91]** | **42.93% [39.69, 46.47]** | 39.60 / 39.56 / 39.47 |
| Team: learned rules | 38.63% [35.04, 42.36] | | 38.55 / 38.62 / 38.72 |
| `qf` + shuffled SapBERT | 37.07% [34.11, 40.14] | 40.87% [37.63, 44.30] | 36.43 / 37.20 / 37.60 |
| `qf` + SapBERT names | 34.61% [31.13, 38.08] | 38.78% [35.14, 42.41] | 33.18 / 34.93 / 35.73 |
| Earlier R-GCN on the list (seed 11) | 19.01% [16.53, 21.80] | 20.32% [17.87, 23.15] | |

## Paired differences, hard input

| Comparison | Points |
| --- | --- |
| `qf` − earlier R-GCN on the list | +20.5 [+16.9, +24.6] |
| `qf` − learned rules | +0.9 [−0.3, +2.2] |
| `qf` − MOTIF alone | −4.1 [−5.3, −3.0] |
| `qf` − MOTIF + rules | −5.1 [−6.4, −3.9] |
| SapBERT names − `qf` | −4.9 [−7.1, −2.6] |
| SapBERT names − shuffled names | −2.5 [−4.5, −0.5] |
| Shuffled names − `qf` | −2.5 [−3.2, −1.7] |

Clean input tells the same story: `qf` − MOTIF + rules −5.7 [−7.0, −4.5];
SapBERT names − `qf` −4.2 [−6.1, −2.1].

## Reading the SapBERT result

The control splits the loss into two parts of about 2.5 points each.

- **Giving proteins an identity costs about 2.5 points.** Shuffled names carry
  no real information but still give every protein its own fixed vector, and
  that alone lowers the score. This echoes the earlier R-GCN, whose per-protein
  vectors were its weak point.
- **The real names cost about another 2.5.** One possible reason, untested:
  proteins with similar names (the same gene family) look alike to SapBERT, so
  the model is pulled toward family members that aren't in the pathway.

So on this task, and with these vectors, names hurt. That matches EvidenceDrop's
text branch, where the trained text model also failed to beat simpler
references.

## Training

20 epochs, each one pass over one draw's training queries, best inner-slice
epoch kept. Kept epochs ran from 11 to 20 (median 18 for `qf`), so most runs
were still improving at the end. Longer training might narrow the remaining
4 points; that is untested. Each run took about 3 to 4 minutes, two at a time.

## What is still different from MOTIF

- MOTIF was pretrained on many graphs; this model learns from scratch on about
  2,000 queries per fold.
- MOTIF sums messages and uses DistMult-style messages with learned relation
  vectors; this model keeps EvidenceDrop's relation-wise mean with a weight
  matrix per relation.
- This model adds a residual connection and layer normalisation to each layer
  so six layers train stably. MOTIF has both too.

Any of these could hold the remaining 4 points. None was tested.

## Notes

- The earlier R-GCN's list result uses its seed-11 team-protocol checkpoints
  only (no retraining).
- SapBERT vectors cover 10,288 of the 10,849 proteins; the other 561 start
  with a zero text vector in both text arms.
- Taken with every earlier result visible, including the team-protocol R-GCN's
  7.7%.

## Checks

- Every arm and seed covers exactly the team's 2,984 queries in each condition.
- `qf_check.py` rebuilds 30 held-out queries from scratch (not from the cache),
  rescores them with the saved checkpoints, and recomputes the hits with a
  plain ranking: no difference.
- All 15 runs of each arm share one code fingerprint, and every checkpoint's
  SHA-256 is verified before scoring.

## Files

`qf.py` (rows, model, training, scoring, rescoring), `qf_compare.py`,
`qf_check.py`, `qf_queue.sh`; `out/qf/`: `runs_qf.tar`, `runs_qf_text.tar` and
`runs_qf_text_shuffled.tar` (45 checkpoints and manifests, one archive per arm), per-arm rows, `compare.json`, logs. The cached query graphs
(`rows_fold*.pkl`) are rebuilt by `qf.py rows FOLD` and are not copied.
