# Phenotypes, and step C (the denoising model): plan, fixed before any of it runs

Written 4 December 2026, 12:40, with every earlier result visible
(`STEP_AB_RESULTS.md`: `qf_sum` 42.69% hard). Exploratory. Same queries,
scoring and team comparison as before.

**Step C was gated on round-1 precision@5 ≥ 0.60, and `qf` measured 0.54.**
The user chose to run step C anyway. That decision was taken after the check
failed and is recorded as such. Part C0 below asks whether a better round 1
clears the bar on its own terms.

## C0: a better round 1 (no training)

- Round 1 is `qf_sum` (all three seeds; each fold's own checkpoint), scored on
  its fold's inner slice, hard input, draws 20 to 23.
- Precision at each rank j = 1..5: the share of queries whose j-th listed pick
  is a recorded member. Precision@k: the mean over ranks 1..k. Averaged over the
  15 runs.
- **Rule for how many picks to add (k):** the largest k from 1 to 5 whose
  precision@k is at least 0.60. If none is, k = 1, flagged as below the bar.
- **Weight of an added pick at rank j:** that rank's slice precision, so a
  pick counts as much as it is likely to be right.

## Phenotypes on `qf_sum`

- **Graph.** The local query graphs gain disease and phenotype nodes, with
  three relations (each with an inverse): protein–phenotype, protein–disease,
  and disease–phenotype (`disease_phenotype_positive`), all from `kg.csv`.
  Absent-phenotype records are left out.
- **Size control.** A disease or phenotype node that touches only one other
  node of the local graph can lie on no path between two proteins, so such
  nodes are removed, repeatedly, until none is left. Protein, function and
  pathway nodes are kept as before.
- **Arms**, each `qf_sum` (summed messages, 20 epochs) with the new nodes:
  - `qf_sum_pheno`: phenotype and disease nodes start at zero, like every other
    non-query node.
  - `qf_sum_pheno_text`: phenotype nodes also get their cached SapBERT vector
    (L2-normalised) through a trainable 768-to-64 projection. Diseases carry no
    text.
- Seeds 11, 17 and 31 on all five folds. Compared with `qf_sum` (paired by
  seed) and the team's arms, hard and clean.
- Not like-for-like with MOTIF, which never saw these relations.

## Step C: the denoising model (`dqf`)

- **Network:** `qf_sum`'s. The query node's links to its inputs carry a weight
  (summed messages scale with it).
- **Training (corruption):** for each training query (the hard draw's five
  inputs, weight 1), also attach a random number of listed proteins: 0 to 6
  real hidden members and 0 to 3 listed non-members, each with a weight drawn
  uniformly from 0.3 to 1. Attached proteins are left out of the loss, so the
  model learns to find the rest. Otherwise as `qf_sum` (20 epochs, best slice
  epoch kept, validated as a plain round 1 with no additions).
- **Inference, three rounds.** Round 1: the five inputs alone, on the team's
  list. Round 2: attach round 1's top k picks (k from C0) at their rank
  weights, rebuild the team's candidate list from the five inputs plus those
  picks (the rules use the picks unweighted), rebuild the local graph, score
  again. Round 3: the same with round 2's top k new picks added to the
  attached set. The answer is round 3's top 20, attached picks included.
  Scoring as always: recorded hidden members in the top 20 ÷ (size − 5).
- **Arms and controls** (all on the same queries, three seeds):
  - `dqf`: as above.
  - `dqf_round1`: `dqf` stopped after round 1 (the "one round" control).
  - `dqf_hard`: as `dqf`, but picks attached at weight 1.
  - `qfsum_rounds`: the `qf_sum` checkpoints, which never saw corruption, run
    through the same three rounds (the "no corruption" control).
- Every round's recall is reported, plus precision@k of the picks actually
  added in each round on the held-out queries.

## Order

C0, then phenotypes, then step C.

## Amendments before anything trains (4 December 2026, 13:00)

Made after C0's result and after measuring graph sizes on 60 training
queries of fold 0 (no model involved), and before any phenotype graph was built
for training or any phenotype result existed.

1. **C0 result:** `qf_sum`'s slice precision by rank is 0.750, 0.675, 0.615,
   0.558, 0.527; precision@5 = 0.625, so k = 5 and **the 0.60 bar is cleared
   by the better round 1**. Rank weights are those five values.
2. **Which disease and phenotype nodes enter.** The local graphs would grow
   about fourfold (median 520 nodes; about 390 diseases and 1,600 phenotypes
   added). So the leaf-removal rule is replaced by a direct one:
   - a phenotype is kept if it connects at least two different proteins of the
     local graph (directly, or through a disease linked to them);
   - a disease is kept if it links at least two of the graph's proteins or
     links to a kept phenotype;
   - phenotypes recorded for more than 50 diseases in the whole graph are left
     out. They link nearly everything (one links 1,411 diseases) and so carry
     little about any pathway. This is a property of the graph, not of any
     label.
3. **Seeds for the phenotype arms:** 11 only (5 runs per arm), because each run
   costs about four times a `qf_sum` run. Across three seeds the earlier arms
   varied by under 0.7 points, so one seed shows any change that matters. The
   comparison is with `qf_sum` seed 11. Step C keeps three seeds.
