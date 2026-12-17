"""Query-first arms beside the team's recorded arms, on identical queries (QF_PLAN.md).

    python3 qf_compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from team_compare import RECORDED, interval

OUT = Path(__file__).parent / "out" / "qf"
ARMS = ["qf", "qf_text", "qf_text_shuffled"]
SEEDS = [11, 17, 31]
TEAM = ["rules_only", "motif_alone", "motif_rules"]


def main():
    rec = pd.read_csv(RECORDED)
    rec = rec[rec.arm.isin(TEAM)][["arm", "seed", "condition", "path", "group", "draw", "recall"]]
    mine = [pd.read_csv(OUT / f"rows_{a}_seed{s}.csv") for a in ARMS for s in SEEDS]
    mine.append(pd.read_csv(OUT / "rows_rgcn_on_list_seed11.csv"))
    mine = pd.concat(mine)[["arm", "seed", "condition", "path", "group", "draw", "recall"]]
    keys = ["path", "draw"]
    want = rec[(rec.arm == "motif_alone")][keys].drop_duplicates()
    for (a, s, c), sub in mine.groupby(["arm", "seed", "condition"]):
        got = sub[keys].drop_duplicates()
        assert len(got) == len(want) == len(got.merge(want, on=keys)) == 2984, f"{a} {s} {c}: query set differs"
    rows = pd.concat([rec, mine])
    # a pathway's value: mean over draws, then seeds
    per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
    per_seed = rows.groupby(["arm", "seed", "condition", "path"], as_index=False).recall.mean()
    out = {"levels": {}, "per_seed": {}, "differences": {}}
    for (a, c), sub in per.groupby(["arm", "condition"]):
        out["levels"][f"{a} | {c}"] = interval(sub.recall, sub.group)
        ps = per_seed[(per_seed.arm == a) & (per_seed.condition == c)].groupby("seed").recall.mean()
        out["per_seed"][f"{a} | {c}"] = {int(k): round(100 * v, 2) for k, v in ps.items()}
    wide = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
    pairs = [("qf", "rgcn_on_list"), ("qf", "rules_only"), ("qf", "motif_alone"), ("qf", "motif_rules"),
             ("qf_text", "qf"), ("qf_text", "qf_text_shuffled"), ("qf_text_shuffled", "qf"),
             ("qf_text", "motif_alone"), ("rgcn_on_list", "motif_alone")]
    for cond in ("hard", "clean"):
        w = wide[wide.condition == cond]
        for a, b in pairs:
            if a in w and b in w and w[a].notna().all() and w[b].notna().all():
                out["differences"][f"{cond}: {a} - {b}"] = interval(w[a] - w[b], w.group)
    (OUT / "compare.json").write_text(json.dumps(out, indent=1))
    for k, v in out["levels"].items():
        print(f"{k:32s} {v['estimate']:6.2f} [{v['low']:.2f}, {v['high']:.2f}]  {out['per_seed'][k]}")
    for k, v in out["differences"].items():
        print(f"{k:42s} {v['estimate']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}]")


if __name__ == "__main__":
    main()
