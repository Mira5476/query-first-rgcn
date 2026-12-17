"""Compare the R-GCN with the team's recorded arms on identical queries (TEAM_PLAN.md).

    python3 team_compare.py SEED

Levels and paired differences use the team's own interval() (5,000 resamples
over overlap groups, seed 20261119), copied from their evaluate.py.
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "out" / "team"
RECORDED = TEAM_ROOT / "results" / "recorded" / "crossval_strict_rows.csv.gz"
README_LEVELS = {("rules_only", "hard"): 38.63, ("motif_alone", "hard"): 43.66, ("motif_rules", "hard"): 44.65,
                 ("motif_rules_evidence", "hard"): 45.68, ("motif_rules_evidence_256", "hard"): 46.14,
                 ("motif_rules", "clean"): 48.66, ("motif_rules_evidence", "clean"): 49.19,
                 ("motif_rules_evidence_256", "clean"): 49.75}
ARMS = ["rules_only", "motif_alone", "motif_rules", "motif_rules_evidence", "motif_rules_evidence_256"]


def interval(values, groups, resamples=5000, seed=20261119):
    """Verbatim logic of the team's evaluate.interval."""
    v, g = np.asarray(values), np.asarray(groups)
    unique = np.unique(g)
    sums = np.array([v[g == x].sum() for x in unique])
    counts = np.array([(g == x).sum() for x in unique])
    ix = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    estimates = sums[ix].sum(1) / counts[ix].sum(1)
    return dict(estimate=100 * float(v.mean()), low=100 * float(np.quantile(estimates, 0.025)),
                high=100 * float(np.quantile(estimates, 0.975)))


def main(seed: int):
    rec = pd.read_csv(RECORDED)
    mine = pd.read_csv(OUT / f"rows_seed{seed}.csv")
    rows = pd.concat([rec[rec.arm.isin(ARMS)][["arm", "condition", "path", "group", "draw", "recall"]],
                      mine[["arm", "condition", "path", "group", "draw", "recall"]]])
    per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
    for (arm, cond), want in README_LEVELS.items():
        got = 100 * per[(per.arm == arm) & (per.condition == cond)].recall.mean()
        if round(got, 2) != want:
            raise SystemExit(f"recorded level mismatch {arm} {cond}: {got:.2f} vs {want}")
    # the R-GCN must cover exactly the recorded queries
    keys = ["path", "draw"]
    rq = rec[(rec.arm == "motif_alone")][keys].drop_duplicates()
    mq = mine[(mine.arm == "rgcn") & (mine.condition == "hard")][keys].drop_duplicates()
    assert len(rq) == len(mq) == len(rq.merge(mq, on=keys)) == 2984, "query sets differ"

    out = {"seed": seed, "levels": {}, "differences": {}}
    for (arm, cond), sub in per.groupby(["arm", "condition"]):
        out["levels"][f"{arm} | {cond}"] = interval(sub.recall, sub.group)
    wide = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
    for cond in ("hard", "clean"):
        w = wide[wide.condition == cond]
        for other in ARMS + ["rgcn_drop_odd"]:
            if other in w and w[other].notna().all():
                left, right = ("rgcn_drop_odd", "rgcn") if other == "rgcn_drop_odd" else ("rgcn", other)
                out["differences"][f"{cond}: {left} - {right}"] = interval(w[left] - w[right], w.group)
    h = wide[wide.condition == "hard"].set_index("path")
    c = wide[wide.condition == "clean"].set_index("path")
    out["differences"]["rgcn: clean - hard"] = interval(c.rgcn - h.rgcn, h.group)
    sub = mine[(mine.arm == "rgcn_drop_odd") & (mine.condition == "hard")]
    out["substitute_dropped_share"] = float(sub.dropped_is_substitute.mean())
    per_fold = mine[mine.arm == "rgcn"].groupby(["condition", "fold", "path"]).recall.mean().groupby(["condition", "fold"]).mean()
    out["rgcn_per_fold"] = {f"{c}|{f}": round(100 * v, 2) for (c, f), v in per_fold.items()}
    # slide 6's one-fold replication: fold 0, seed 11 of the recorded arms
    f0 = rec[(rec.fold == 0) & (rec.seed == 11) & (rec.condition == "hard")].groupby(["arm", "path"]).recall.mean().groupby("arm").mean()
    out["fold0_seed11_recorded"] = {a: round(100 * v, 2) for a, v in f0.items() if a in ARMS}
    mf0 = mine[(mine.arm == "rgcn") & (mine.condition == "hard") & (mine.fold == 0)].groupby("path").recall.mean().mean()
    out["fold0_seed11_rgcn"] = round(100 * mf0, 2)
    (OUT / f"compare_seed{seed}.json").write_text(json.dumps(out, indent=1))
    for k, v in out["levels"].items():
        print(f"{k:40s} {v['estimate']:6.2f} [{v['low']:.2f}, {v['high']:.2f}]")
    for k, v in out["differences"].items():
        print(f"{k:50s} {v['estimate']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}]")
    print("substitute dropped", round(out["substitute_dropped_share"], 3))
    print("per fold", out["rgcn_per_fold"])
    print("fold 0 seed 11 recorded", out["fold0_seed11_recorded"], "rgcn", out["fold0_seed11_rgcn"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
