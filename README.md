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
- **Starting point:** the earlier R-GCN scored 7.69%. The four changes that closed the gap are explained under [How it works](#how-it-works).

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

### The problem

Curated pathway databases are incomplete, so a model that ranks the proteins most likely to belong with a few known members gives a lab a short list to test. Real starting sets can include a wrong protein, so each query here gives five proteins from a pathway with one of them swapped for a decoy, matched on degree and annotation counts so it can't be spotted by being unusual. The model has to rank the rest of the pathway without being told which input is wrong. Recall@20 is the share of the pathway's hidden members found in the top 20. Picking at random scores 0.18%.

### Why the first R-GCN failed

The R-GCN I started from gave every protein one trained vector and scored all ~10,800 proteins. That vector is the same for every query, so the model has no way to say "this protein belongs with *these* five inputs, but not with others." Pathway membership depends on context, and a fixed vector per protein can't hold context. It scored 7.69%.

### What query-first changes

![Query-first message passing](docs/query_first.svg)

1. **Make it a reranking problem.** The team's rules already produce a list of about 115 candidates per query, and MOTIF reorders that list. Scoring the same list put my model on exactly MOTIF's task, which made the comparison one to one. This step alone was +11.3 points.
2. **Start message passing from the query.** For each query I build a local graph of about 500 nodes: the inputs, the candidates, their function terms and their training pathways. An anonymous query node is joined to the five inputs by the membership relation, so the query looks like an unknown pathway. Every node starts at zero except the query node, which carries a learned vector at every layer. Six R-GCN layers (with residual connections and LayerNorm) spread that signal through the graph, and a small head scores each candidate, trained with a pairwise ranking loss. Because every vector starts at zero except the query's, what the model knows about a candidate is exactly how the query's signal reaches it. This is the labeling trick that NBFNet uses on knowledge graphs. It was the decisive change: +20.5 points.
3. **Sum messages instead of averaging them.** An average throws away *how many* neighbors carry the query's signal, and that count is what the team's vote rule relies on: a candidate linked to four of the inputs' pathways is a better bet than one linked to one. Sums keep that count. Xu et al. (2019) show that sums can tell apart neighborhoods that means can't. +3.2 points.
4. **Train longer.** 40 epochs instead of 20: +1.1 points, ending at 43.77%.

### How I tested it

- **Every experiment was planned first.** I ran 19, each with a written plan and decision rule before any result. All of them, including the failures, are in `notes/`.
- **No query is scored by a model that trained on it.** The team's 746 training pathways are split into five folds, and each fold is scored by models trained on the other four. Each held-out fold's memberships are deleted from the graph before anything is built.
- **Parity is a test, not a shrug.** "No significant difference" doesn't show two models are equal; a noisy test produces it too. So before the runs I fixed an equivalence margin: parity only if the whole 95% interval of the difference lies inside ±1.0 point. Both comparisons with MOTIF passed.
- **Intervals respect overlap.** Pathways share members, so queries aren't independent. The intervals resample whole groups of overlapping pathways (5,000 times), paired by query.
- **Reproduce before comparing.** I rebuilt the team's rules-only combiner and matched all 8,952 recorded hit counts before trusting any comparison built on it.
- **Audit for leaks.** One combiner had been fit on four copies of each query, which lets it memorize. Refit on one copy, its gain fell from +0.93 to +0.85, and `combiner_guard.py` now refuses any query seen twice.

### Where the remaining recall goes

On the team's 256-candidate lists, Recall@20 is capped at 79.4% because some members never reach the list. Perfect ordering of the list would give 63.7%, and the team's best system reaches 46.1%. So about as much is lost to members missing from the list (15.7 points) as to ordering it (17.5). My model turned out to be better at *selecting* than *ranking*: its top 115 of 512 candidates held 6.46 more points of hidden members than the rules' list.

### What didn't work

Every addition had a decision rule written before it ran, and none passed.

- Protein-name vectors inside the network lowered recall by 4.9 points.
- Feeding the model's top picks back in as extra inputs lowered it by 3.0 points.
- Mined graph rules and DepMap co-essentiality picked pathway members less often than the system's own next-ranked candidates.
- SapBERT gene-name similarity was the only outside signal that helped: +0.85 points on the team's best system, below the team's 1-point bar. A rule counting shared gene-symbol prefixes reproduced 68% of that gain, so it mostly reflects how gene families are named.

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
- With no wrong input, the model with rules trails MOTIF with rules by 0.38 points [−0.73, −0.04]: inside the margin, but likely a small real deficit.
- The team ran a deletion test on its own system's evidence; the query-first model hasn't had one.
- It ranks the team's candidate lists, so it can't find a member the lists miss. Turning longer lists into recall is the open problem.
- It needs the team's package to run (see Quickstart).

## Credits and license

- Built November–December 2026 as my branch of *Traceable Graph Evidence* (Carol Kiekhaefer, David Velarde, Miguel Ramirez), CSCI 5922, CU Boulder. Published from one clean commit.
- PrimeKG: Chandak, Huang and Zitnik, "Building a knowledge graph to enable precision medicine," *Scientific Data* (2023).
- My code is under the MIT License (see `LICENSE`). The team's package is not included or relicensed.
- AI-assisted: I directed two Claude sessions, one helping design the experiments and decision rules and one writing and running most of the code. I set the direction, approved each experiment and made every decision to stop.
