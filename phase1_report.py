"""Phase 1 reports (PHASE1_PLAN.md). Kept apart from phase1.py so editing it never touches the training code hash.

    python3 phase1_report.py arm ARM      gated comparison against qf_sum_40 -> out/phase1/compare_ARM.json
    python3 phase1_report.py decide       kept arms -> out/phase1/combined_config.json
    python3 phase1_report.py coverage     list coverage and perfect-ordering ceilings (held-out queries)
    python3 phase1_report.py epochs       every run's kept epoch
"""
from __future__ import annotations

import json, sys

import numpy as np, pandas as pd

from overlap import interval
import phase1 as P
import qf3

KEY = ["fold", "condition", "path", "group", "draw"]
SINGLE = ("ep80", "listwise", "list256", "list512", "w128")


def per_query(files):
    df = pd.concat([pd.read_csv(f) for f in files])
    assert sorted(df.seed.unique()) == list(P.SEEDS)
    counts = df.groupby("seed").size()
    assert (counts == 2 * 2984).all(), counts.to_dict()
    return df, df.groupby(KEY).recall.mean().reset_index()


def reference():
    return per_query([qf3.OUT / f"rows_qf_sum_40_seed{s}.csv" for s in P.SEEDS])


def arm_report(arm):
    rdf, ref = reference()
    adf, a = per_query([P.OUT / f"rows_{arm}_seed{s}.csv" for s in P.SEEDS])
    w = ref.merge(a, on=KEY, suffixes=("_ref", "_arm"), validate="one_to_one")
    assert len(w) == len(ref) == len(a) == 2 * 2984
    res = {"arm": arm, "config": P.config(arm), "levels": {}, "differences": {}, "per_seed": {}, "per_fold": {}}
    for cond in ("hard", "clean"):
        c = w[w.condition == cond]
        res["levels"][cond] = {"reference": interval(c.recall_ref, c.group), "arm": interval(c.recall_arm, c.group)}
        res["differences"][cond] = interval(c.recall_arm - c.recall_ref, c.group)
        res["per_seed"][cond] = {int(s): round(100 * g.recall.mean(), 2) for s, g in adf[adf.condition == cond].groupby("seed")}
        res["per_fold"][cond] = {int(k): {"reference": round(100 * g.recall_ref.mean(), 2), "arm": round(100 * g.recall_arm.mean(), 2)}
                                 for k, g in c.groupby("fold")}
    h, cl = res["differences"]["hard"], res["differences"]["clean"]
    res["verdict"] = {"rule": "keep if hard difference >= +0.5 with 95% lower end > 0, and clean difference's 95% upper end >= 0",
                      "hard_passes": bool(h["estimate"] >= 0.5 and h["ci95"][0] > 0),
                      "clean_safeguard_holds": bool(cl["ci95"][1] >= 0)}
    res["verdict"]["kept"] = res["verdict"]["hard_passes"] and res["verdict"]["clean_safeguard_holds"]
    man = [json.loads((P.OUT / f"{arm}_fold{k}_seed{s}.json").read_text()) for k in range(5) for s in P.SEEDS]
    assert len({m["code_sha256"] for m in man}) == 1
    res["kept_epochs"] = [{"fold": m["fold"], "seed": m["seed"], "kept_epoch": m["kept_epoch"], "of": m["config"]["epochs"],
                           "wall_min": round(m["wall_s"] / 60, 1), "peak_rss_mb": round(m["peak_rss_mb"])} for m in man]
    res["code_sha256"] = man[0]["code_sha256"]
    if arm == "ep80":  # epochs 1-40 should repeat the reference exactly
        diffs = []
        for m in man:
            r = json.loads((qf3.OUT / f"qf_sum_40_fold{m['fold']}_seed{m['seed']}.json").read_text())
            diffs.append(max(abs(a["slice_recall20"] - b["slice_recall20"]) for a, b in zip(m["checks"][:40], r["checks"])))
        res["first_40_epochs_match_reference"] = {"max_abs_diff": max(diffs), "runs_identical": int(sum(d == 0 for d in diffs))}
    (P.OUT / f"compare_{arm}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("levels", "differences", "verdict")}, indent=1, default=float))


def decide():
    rs = {a: json.loads((P.OUT / f"compare_{a}.json").read_text()) for a in SINGLE}
    kept = [a for a in SINGLE if rs[a]["verdict"]["kept"]]
    lists = [a for a in ("list256", "list512") if a in kept]
    if len(lists) == 2:  # the larger hard gain; 256 on a tie
        g = {a: rs[a]["differences"]["hard"]["estimate"] for a in lists}
        drop = "list512" if g["list256"] >= g["list512"] else "list256"
        kept_used = [a for a in kept if a != drop]
    else:
        kept_used = kept
    cfg = dict(epochs=80 if "ep80" in kept_used else 40, loss="listwise" if "listwise" in kept_used else "pairwise",
               cut=256 if "list256" in kept_used else 512 if "list512" in kept_used else None, dim=128 if "w128" in kept_used else 64)
    out = {"kept": kept, "used": kept_used, "config": cfg, "run": len(kept_used) >= 2,
           "phase1_model": "combined" if len(kept_used) >= 2 else kept_used[0] if kept_used else "qf_sum_40 (reference)"}
    (P.OUT / "combined_config.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return out


def coverage():
    cov = pd.concat([pd.read_csv(P.OUT / f"coverage_fold{k}.csv") for k in range(5)])
    cov = cov[cov.part.isin(["test_hard", "test_clean"])]
    out = {}
    for cond, c in cov.groupby("condition"):
        assert len(c) == 2984
        out[cond] = {}
        for L in ("115", "256", "512"):
            x = c[f"listed_{L}"]
            out[cond][L] = {"coverage": round(100 * (x / c.hidden).mean(), 2),
                            "perfect_ordering_ceiling": round(100 * (np.minimum(20, x) / c.hidden).mean(), 2)}
        out[cond]["ceiling_with_every_member_listed"] = round(100 * (np.minimum(20, c.hidden) / c.hidden).mean(), 2)
    (P.OUT / "coverage.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def epochs():
    rows = []
    for f in sorted(P.OUT.glob("*_fold*_seed*.json")):
        m = json.loads(f.read_text())
        rows.append(dict(arm=m["arm"], fold=m["fold"], seed=m["seed"], kept_epoch=m["kept_epoch"], of=m["config"]["epochs"],
                         wall_min=round(m["wall_s"] / 60, 1)))
    df = pd.DataFrame(rows).sort_values(["arm", "fold", "seed"])
    df.to_csv(P.OUT / "kept_epochs.csv", index=False)
    print(df.groupby("arm").agg(runs=("kept_epoch", "size"), min=("kept_epoch", "min"), median=("kept_epoch", "median"),
                                max=("kept_epoch", "max"), at_final=("kept_epoch", lambda s: int((s == df.loc[s.index, "of"]).sum())),
                                wall_min=("wall_min", "mean")).to_string())


if __name__ == "__main__":
    {"arm": lambda: arm_report(sys.argv[2]), "decide": decide, "coverage": coverage, "epochs": epochs}[sys.argv[1]]()
