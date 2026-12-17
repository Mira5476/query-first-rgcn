"""QF40_PLAN.md: qf_sum_40 against MOTIF alone and qf_sum, with the equivalence rule fixed in advance."""
import json
import pandas as pd
from overlap import interval  # the team's bootstrap with 95% and nominal 98%
import qf as Q
from team_compare import RECORDED

COLS = ["arm", "seed", "condition", "path", "group", "draw", "recall"]
rec = pd.read_csv(RECORDED); rec = rec[rec.arm.isin(["rules_only", "motif_alone", "motif_rules"])][COLS]
parts = [rec]
for s in (11, 17, 31):
    parts.append(pd.read_csv(Q.OUT / "step_b" / f"rows_qf_sum_seed{s}.csv")[COLS])
    parts.append(pd.read_csv(Q.OUT / "step_b40" / f"rows_qf_sum_40_seed{s}.csv")[COLS])
rows = pd.concat(parts)
want = rec[rec.arm == "motif_alone"][["path", "draw"]].drop_duplicates()
for (a, s, c), g in rows[rows.arm.isin(["qf_sum", "qf_sum_40"])].groupby(["arm", "seed", "condition"]):
    got = g[["path", "draw"]].drop_duplicates()
    assert len(got) == len(got.merge(want, on=["path", "draw"])) == 2984, (a, s, c)
per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
w = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
res = {"levels": {}, "per_seed": {}, "differences": {}}
for (a, c), g in per.groupby(["arm", "condition"]):
    res["levels"][f"{a} | {c}"] = interval(g.recall, g.group)
    res["per_seed"][f"{a} | {c}"] = rows[(rows.arm == a) & (rows.condition == c)].groupby(["seed", "path"]).recall.mean().groupby("seed").mean().mul(100).round(2).to_dict()
for cond in ("hard", "clean"):
    x = w[w.condition == cond]
    for a, b in (("qf_sum_40", "motif_alone"), ("qf_sum_40", "qf_sum"), ("qf_sum_40", "motif_rules"), ("qf_sum_40", "rules_only")):
        if x[a].notna().all() and x[b].notna().all():
            res["differences"][f"{cond}: {a} - {b}"] = interval(x[a] - x[b], x.group)
d = res["differences"]["hard: qf_sum_40 - motif_alone"]
res["equivalence"] = {"rule": "parity only if the 95% interval of (qf_sum_40 - MOTIF alone) lies within +/-1.0 point",
                      "parity": bool(d["ci95"][0] > -1.0 and d["ci95"][1] < 1.0)}
kept = [json.load(open(Q.OUT / "step_b40" / f"qf_sum_40_fold{k}_seed{s}.json"))["kept_epoch"] for s in (11, 17, 31) for k in range(5)]
res["kept_epochs"] = sorted(kept)
(Q.OUT / "step_b40" / "compare.json").write_text(json.dumps(res, indent=1))
for k, v in res["levels"].items():
    print(f"{k:24s} {v['estimate']:6.2f} {[round(y, 2) for y in v['ci95']]} {res['per_seed'][k]}")
for k, v in res["differences"].items():
    print(f"{k:38s} {v['estimate']:+6.2f} 95% {[round(y, 2) for y in v['ci95']]} 98% {[round(y, 2) for y in v['ci98_nominal']]}")
print("equivalence:", res["equivalence"]); print("kept epochs:", res["kept_epochs"])
