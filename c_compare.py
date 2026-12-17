"""Phenotype arms and step C beside qf_sum and the team's arms (C_PLAN.md).

    python3 c_compare.py pheno
    python3 c_compare.py dqf
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from qf import OUT as QF_OUT
from team_compare import RECORDED, interval

TEAM = ["rules_only", "motif_alone", "motif_rules"]
COLS = ["arm", "seed", "condition", "path", "group", "draw", "recall"]


def team_rows():
    rec = pd.read_csv(RECORDED)
    return rec[rec.arm.isin(TEAM)][COLS]


def check(rows, mine):
    keys = ["path", "draw"]
    want = rows[rows.arm == "motif_alone"][keys].drop_duplicates()
    for (a, s, c), sub in rows[rows.arm.isin(mine)].groupby(["arm", "seed", "condition"]):
        got = sub[keys].drop_duplicates()
        assert len(got) == len(got.merge(want, on=keys)) == 2984, f"{a} {s} {c}"


def report(rows, pairs, name):
    per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
    out = {"levels": {}, "differences": {}}
    for (a, c), sub in per.groupby(["arm", "condition"]):
        out["levels"][f"{a} | {c}"] = interval(sub.recall, sub.group)
    wide = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
    for cond in ("hard", "clean"):
        w = wide[wide.condition == cond]
        for a, b in pairs:
            if a in w and b in w and w[a].notna().all() and w[b].notna().all():
                out["differences"][f"{cond}: {a} - {b}"] = interval(w[a] - w[b], w.group)
    for k, v in out["levels"].items():
        print(f"{k:30s} {v['estimate']:6.2f} [{v['low']:.2f}, {v['high']:.2f}]")
    for k, v in out["differences"].items():
        print(f"{k:42s} {v['estimate']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}]")
    return out


def pheno():
    mine = ["qf_sum", "qf_sum_pheno", "qf_sum_pheno_text"]
    parts = [team_rows(), pd.read_csv(QF_OUT / "step_b" / "rows_qf_sum_seed11.csv")[COLS]]
    for a in mine[1:]:
        parts.append(pd.read_csv(QF_OUT / "pheno" / f"rows_{a}_seed11.csv")[COLS])
    rows = pd.concat(parts)
    check(rows, mine)
    out = report(rows, [("qf_sum_pheno", "qf_sum"), ("qf_sum_pheno_text", "qf_sum"),
                        ("qf_sum_pheno_text", "qf_sum_pheno"), ("qf_sum_pheno", "motif_alone"),
                        ("qf_sum_pheno", "motif_rules")], "pheno")
    (QF_OUT / "pheno" / "compare.json").write_text(json.dumps(out, indent=1))


def dqf():
    parts = [team_rows()]
    for s in (11, 17, 31):
        parts.append(pd.read_csv(QF_OUT / "step_b" / f"rows_qf_sum_seed{s}.csv")[COLS])
        for a in ("dqf", "dqf_hard", "qfsum_rounds"):
            d = pd.read_csv(QF_OUT / "dqf" / f"rows_{a}_seed{s}.csv")
            for rnd in (1, 2, 3):
                parts.append(d[d["round"] == rnd].assign(arm=f"{a}_r{rnd}")[COLS])
    rows = pd.concat(parts)
    mine = [a for a in rows.arm.unique() if a not in TEAM]
    check(rows, mine)
    # consistency: the no-corruption control's round 1 is qf_sum itself
    a = rows[rows.arm == "qfsum_rounds_r1"].sort_values(["seed", "condition", "path", "draw"]).recall.values
    b = rows[rows.arm == "qf_sum"].sort_values(["seed", "condition", "path", "draw"]).recall.values
    print("qfsum_rounds round 1 equals qf_sum on every query:", bool((abs(a - b) < 1e-12).all()))
    pairs = [("dqf_r3", "dqf_r1"), ("dqf_r2", "dqf_r1"), ("dqf_r3", "dqf_hard_r3"), ("dqf_r3", "qfsum_rounds_r3"),
             ("qfsum_rounds_r3", "qf_sum"), ("dqf_r1", "qf_sum"), ("dqf_r3", "qf_sum"), ("dqf_r3", "motif_alone"),
             ("dqf_r3", "motif_rules")]
    out = report(rows, pairs, "dqf")
    picks = pd.concat([pd.read_csv(QF_OUT / "dqf" / f"picks_{a}_seed{s}.csv") for a in ("dqf", "dqf_hard", "qfsum_rounds")
                       for s in (11, 17, 31)])
    out["pick_precision"] = {f"{a} | {c} | round {r}": round(float(v), 4)
                             for (a, c, r), v in picks.groupby(["arm", "condition", "round"]).precision.mean().items()}
    for k, v in out["pick_precision"].items():
        print("picks right:", k, v)
    (QF_OUT / "dqf" / "compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"pheno": pheno, "dqf": dqf}[sys.argv[1]]()
