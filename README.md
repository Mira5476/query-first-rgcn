# Query-First R-GCN for Pathway Completion

A graph neural network trained from scratch that starts message passing from the query. Given 5 proteins from a biological pathway (one a decoy), it ranks the rest of the pathway. It reaches 43.77% Recall@20 on PrimeKG, level with my team's pretrained, fine-tuned model, with no pretraining.

![Waterfall chart: Recall@20 rose from 7.69% to 43.77% in four steps](docs/recall_waterfall.svg)

## Results

Recall@20 on the team's 2,984 queries with one wrong input, scored on held-out folds. The intervals are 95% group bootstraps (5,000 resamples), paired by query.

| System | Recall@20 | Difference vs. MOTIF [95%] |
|---|---|---|
| Team's rules alone | 38.63% | |
| MOTIF alone (team's model, pretrained and fine-tuned) | 43.66% | |
| **Query-first model alone (this repo)** | **43.77%** | +0.11 [−0.38, +0.61] |
| MOTIF + rules | 44.65% | |
| **Query-first model + rules** | **44.76%** | +0.11 [−0.30, +0.48] |
| Team's best system | 46.14% | |

- **Parity:** both differences lie inside a ±1.0-point equivalence margin fixed before the runs.
- **Added to the team's best system:** +0.26 points [+0.13, +0.39], below the team's 1-point bar for adopting a change.
- **Starting point:** the earlier R-GCN scored every protein and reached 7.69%. It got to 43.77% in four steps: ranking the team's ~115-candidate list (+11.3 points), starting message passing from the query (+20.5), summing messages instead of averaging (+3.2) and training longer (+1.1).

**Rigor**
- I ran 19 experiments. Each had a written plan and decision rule before any results, and every one, including the failures, is in `notes/`.
- I reproduced the team's rules-only combiner exactly before comparing anything (0 of 8,952 hit counts differ).
- **Leak audit:** one combiner had seen each query 4 times. After refitting it on one copy of each query, its gain fell from +0.93 to +0.85, and `combiner_guard.py` now refuses any query seen twice.

## My part

This is my branch of *Traceable Graph Evidence*, a 3-person project for CSCI 5922 (Neural Networks) at CU Boulder. This repo holds only my code.

**My part**
- The query-first R-GCN: query graphs, network, training and scoring (`qf.py`, `qf2.py`, `qf3.py`, `model.py`)
- The diagnosis of the earlier R-GCN: it scored every protein, and each protein's vector was the same whatever the query
- The experiment plans and decision rules, the comparisons with the team's recorded results, the reproduction check, the leak audit and the repeated-query guard
- The experiments that didn't clear the bar: gene-name similarity, mined graph rules, GO complexes and DepMap co-essentiality

**Teammates' part** (not in this repo)
- **Shared team work** with Carol Kiekhaefer and David Velarde: the `pathway_completion` package (graph, folds, query draws, the two rules, candidate lists and score combiner), MOTIF fine-tuning and the team's recorded results
- **David Velarde:** a gradient-boosted re-ranker on top of MOTIF (his own branch)

## How it works

![Query-first message passing](docs/query_first.svg)

The earlier R-GCN gave every protein one trained vector. That vector is the same for every query, so the model couldn't say that a protein belongs with these five inputs but not with others.

This model adds an anonymous query node joined to the five inputs and starts message passing from it, so every protein's vector depends on the query. It scores the same candidate lists as MOTIF, on the same queries, folds and seeds, which makes the comparison one to one.

## Quickstart

Every script needs the team's `pathway_completion` package, which holds the graph, folds, rules and recorded results. That package isn't public, so these commands only run with a copy of it.

```bash
git clone https://github.com/Mira5476/query-first-rgcn && cd query-first-rgcn
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export TEAM_ROOT=/path/to/primekg-pathway-completion
python -m pytest tests.py -q
python qf3.py train 0 11   # 6 to 11 min on one CPU; keeps epoch 35 at 0.5269 validation Recall@20
```

Python 3.10 or later, on CPU. `settings.py` holds every path. Outputs go to `out/`. The commands behind each result are in `notes/`.

## Layout

```
qf.py, qf2.py, qf3.py         the query-first model: query graphs, network, training, scoring
model.py                      the R-GCN layer it builds on
*_compare.py, parity*.py      comparisons with the team's recorded results
phase0.py, phase1*.py         learning curve, where recall is lost, one-change arms
phase3a.py                    rule prior + learned correction on longer lists
dqf.py, c0.py, c_compare.py   feeding the model's top picks back in as inputs
names*.py, audit_dups.py      gene-name similarity, and the audit that corrected it
systematic.py, phase4*.py     mined graph rules, GO complexes, DepMap profiles
combiner_guard.py             refuses a query seen twice in a combiner fit
metrics.py, tests.py          Recall@20, group bootstrap, checks run before training
*_queue.sh                    the exact job queues used
notes/                        every plan (written before its results) and every result
data/                         small inputs and the hashes of the large ones
docs/                         the charts in this README
```

## Limits and next steps

- **All results are development evidence on the 746 training pathways.** None has been confirmed on the 125 reserved pathways. That check is the next step.
- Outside signals mostly didn't help. Of gene names, protein complexes, DepMap co-essentiality and mined graph rules, only gene-name similarity helped (+0.85 points), which is below the team's 1-point bar.
- The model ranks the team's candidate lists, so it can't find a pathway member the lists miss. About half the lost recall comes from members missing from the list and half from the list's order.
- It needs the team's package to run (see Quickstart).

## Credits and license

- Built November–December 2026 as my branch of *Traceable Graph Evidence* (Carol Kiekhaefer, David Velarde, Miguel Ramirez), CSCI 5922, CU Boulder. Published from one clean commit.
- PrimeKG: Chandak, Huang and Zitnik, "Building a knowledge graph to enable precision medicine," *Scientific Data* (2023).
- My code is under the MIT License (see `LICENSE`). The team's package is not included or relicensed.
- AI-assisted: I directed two Claude sessions, one helping design the experiments and decision rules and one writing and running most of the code. I set the direction, approved each experiment and made every decision to stop.
