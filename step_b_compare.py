"""Steps A and B beside qf and the team's arms, on identical queries (NEXT_PLAN.md).

    python3 step_b_compare.py
"""

from __future__ import annotations

import json

import pandas as pd

from qf import OUT as QF_OUT
from team_compare import RECORDED, interval

TEAM = ["rules_only", "motif_alone", "motif_rules"]
SEEDS = (11, 17, 31)


def main():
    rec = pd.read_csv(RECORDED)
    rec = rec[rec.arm.isin(TEAM)][["arm", "seed", "condition", "path", "group", "draw", "recall"]]
    parts = [rec]
    for s in SEEDS:
        parts.append(pd.read_csv(QF_OUT / f"rows_qf_seed{s}.csv"))
        for a in ("qf_sum", "qf_40"):
            parts.append(pd.read_csv(QF_OUT / "step_b" / f"rows_{a}_seed{s}.csv"))
    parts.append(pd.read_csv(QF_OUT / "step_a" / "rows_qf_3seed_rank.csv"))
    rows = pd.concat([p[rec.columns] for p in parts])
    keys = ["path", "draw"]
    want = rec[rec.arm == "motif_alone"][keys].drop_duplicates()
    for (a, s, c), sub in rows[~rows.arm.isin(TEAM)].groupby(["arm", "seed", "condition"]):
        got = sub[keys].drop_duplicates()
        assert len(got) == len(got.merge(want, on=keys)) == 2984, f"{a} {s} {c}"
    per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
    per_seed = rows.groupby(["arm", "seed", "condition", "path"], as_index=False).recall.mean()
    out = {"levels": {}, "per_seed": {}, "differences": {}}
    for (a, c), sub in per.groupby(["arm", "condition"]):
        out["levels"][f"{a} | {c}"] = interval(sub.recall, sub.group)
        ps = per_seed[(per_seed.arm == a) & (per_seed.condition == c)].groupby("seed").recall.mean()
        out["per_seed"][f"{a} | {c}"] = {int(k): round(100 * v, 2) for k, v in ps.items()}
    wide = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
    for cond in ("hard", "clean"):
        w = wide[wide.condition == cond]
        for a, b in (("qf_sum", "qf"), ("qf_40", "qf"), ("qf_3seed_rank", "qf"), ("qf_sum", "motif_alone"),
                     ("qf_40", "motif_alone"), ("qf_sum", "motif_rules"), ("qf_sum", "rules_only")):
            if a in w and b in w and w[a].notna().all() and w[b].notna().all():
                out["differences"][f"{cond}: {a} - {b}"] = interval(w[a] - w[b], w.group)
    slices = {}
    for a, d in (("qf", QF_OUT / "runs"), ("qf_sum", QF_OUT / "step_b"), ("qf_40", QF_OUT / "step_b")):
        v = [json.loads((d / f"{a}_fold{k}_seed{s}.json").read_text()) for s in SEEDS for k in range(5)]
        slices[a] = {"mean_kept_slice": sum(x["kept_slice_recall20"] for x in v) / len(v),
                     "kept_epochs": sorted(x["kept_epoch"] for x in v)}
    out["slices"] = slices
    (QF_OUT / "step_b" / "compare.json").write_text(json.dumps(out, indent=1))
    for k, v in out["levels"].items():
        print(f"{k:26s} {v['estimate']:6.2f} [{v['low']:.2f}, {v['high']:.2f}]  {out['per_seed'][k]}")
    for k, v in out["differences"].items():
        print(f"{k:38s} {v['estimate']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}]")
    for a, v in slices.items():
        print(a, "mean kept slice", round(v["mean_kept_slice"], 4), "kept epochs", v["kept_epochs"])


if __name__ == "__main__":
    main()
