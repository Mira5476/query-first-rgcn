# Phase 3a: the rule prior on long local lists. Results

Recorded 7 December 2026 from the user's report of the Colab run (`phase3a.py all`, plan `PHASE3A_PLAN.md`).

**The per-query outputs (`out/phase3a/` on the user's Google Drive) have not been copied to the Mac, so only the numbers below are recorded.** The other arms, intervals and kept epochs are in that folder's `report.json`; copying the folder to `~/evidenceDrop/pathway_task/out/phase3a/` will let this file be completed.

## Verdict: the rule fails, and Phase 3b is off

| Contrast (hard input, paired by query, team's group bootstrap) | Difference [95%] |
|---|---|
| **`res512` − reference** (`qf_sum_40` + rules through the team's combiner, ~115 lists, 44.76%) | **−0.67 [−1.21, −0.12]** |

- **Rule (fixed in the plan):** pass at +0.5 or more with the 95% lower end above zero, with the clean safeguard.
- **Outcome:** the residual model on the 512 lists is reliably *worse* than the reference. Whole-graph scoring (Phase 3b), which depended on a pass, will not be run.

## Cascade check (descriptive)

| Coverage of hidden members, hard input | Difference [95%] |
|---|---|
| `res512`'s top 115 of the 512 list − the rules' ~115 list | **+6.46 [+5.51, +7.51]** |

- **No pre-set bar:** the plan fixed no numeric bar for this check ("descriptive … no rule is fixed for it").
- **Decision:** on this result the user decided to plan the cascade (Phase 3c, `PHASE3C_PLAN.md`).
- **The reading:** the residual model is a better *selector* of candidates than the rules, even though it is a worse *ranker* of the top 20.
