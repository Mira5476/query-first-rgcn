"""OVERLAP_PLAN.md with amendment 1: does qf_sum find hidden members that the team's combined system misses?

    python3 overlap.py

Phase 1 runs the three checks on the P29 `baseline` scores and stops if any fails.
Phase 2 rescores the saved qf_sum checkpoints (inference only) and computes the overlap.
"""

from __future__ import annotations
from settings import DATA  # noqa: E402,F401  (paths; puts the team package on sys.path)

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import qf as Q
import qf2
from step_a import raw_scores
from team_compare import RECORDED

OUT = Path(__file__).parent / "out" / "overlap"
P29 = DATA / "p29_baseline_scores.npz"
SEEDS = (11, 17, 31)
KIND = {"test_hard": "hard", "test_clean": "clean"}


def top20(kg, pool, visible, s_vis):
    ids = pool[visible]
    return ids[np.lexsort((kg.tie[ids], -np.asarray(s_vis, dtype=np.float64)))[:20]]


def interval(values, groups, resamples=5000, seed=20261119):
    """The team's evaluate.interval, returning the 1, 2.5, 97.5 and 99 percentiles too."""
    v, g = np.asarray(values), np.asarray(groups)
    unique = np.unique(g)
    sums = np.array([v[g == x].sum() for x in unique])
    counts = np.array([(g == x).sum() for x in unique])
    ix = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    est = sums[ix].sum(1) / counts[ix].sum(1)
    q = np.quantile(est, [0.01, 0.025, 0.975, 0.99])
    return {"estimate": 100 * float(v.mean()), "ci95": [100 * float(q[1]), 100 * float(q[2])],
            "ci98_nominal": [100 * float(q[0]), 100 * float(q[3])]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kg = Q.D.load()
    z = np.load(P29)
    rec = pd.read_csv(RECORDED)
    rec = rec[rec.arm == "motif_rules_evidence"].set_index(["condition", "path", "draw", "seed"]).hits

    # ---------------- phase 1: checks on the system's scores ----------------
    checks = {"coverage_missing": {"hard": 0, "clean": 0}, "length_mismatch": 0, "hit_mismatch": 0, "queries": {"hard": 0, "clean": 0}}
    sys_top, sys_hits = {}, []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        for name, kind in KIND.items():
            for r in rows[name]:
                checks["queries"][kind] += 1
                target_ids = set(r["pool"][r["target"]].tolist())
                for s in SEEDS:
                    key = f"{k}|{s}|{kind}|{r['path']}|{r['draw']}"
                    if key not in z.files:
                        checks["coverage_missing"][kind] += 1
                        continue
                    sc = z[key]
                    if len(sc) != int(r["visible"].sum()):
                        checks["length_mismatch"] += 1
                        continue
                    t = top20(kg, r["pool"], r["visible"], sc)
                    hits = len(target_ids & set(t.tolist()))
                    if hits != int(rec.loc[(kind, r["path"], r["draw"], s)]):
                        checks["hit_mismatch"] += 1
                    sys_top[(kind, r["path"], r["draw"], s)] = t
                    sys_hits.append(dict(condition=kind, path=r["path"], draw=r["draw"], seed=s, recall=hits / r["den"]))
        del rows
    sh = pd.DataFrame(sys_hits)
    checks["system_recall"] = {c: round(float(100 * g.groupby("path").recall.mean().mean()), 2) for c, g in sh.groupby("condition")}
    checks["passed"] = bool(checks["coverage_missing"]["hard"] == 0 and checks["length_mismatch"] == 0
                        and checks["hit_mismatch"] == 0 and checks["queries"]["hard"] == 2984
                        and checks["system_recall"].get("hard") == 45.68)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    if not checks["passed"]:
        print("A check failed; stopping before any overlap figure.")
        sys.exit(1)

    # ---------------- phase 2: qf_sum top-20s and the overlap ----------------
    torch.set_num_threads(2)
    out, qf_mismatch = [], 0
    saved = {s: pd.read_csv(qf2.OUT / f"rows_qf_sum_seed{s}.csv").set_index(["condition", "path", "draw"]).hits for s in SEEDS}
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        models = {}
        for s in SEEDS:
            m = json.loads((qf2.OUT / f"qf_sum_fold{k}_seed{s}.json").read_text())
            ck = qf2.OUT / f"qf_sum_fold{k}_seed{s}.pt"
            assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
            net = qf2.make_model("qf_sum", s)
            net.load_state_dict(torch.load(ck))
            models[s] = net.eval()
        for name, kind in KIND.items():
            qs = {s: raw_scores(models[s], rows[name]) for s in SEEDS}
            for i, r in enumerate(rows[name]):
                T = set(r["pool"][r["target"]].tolist())
                Qt = {s: set(top20(kg, r["pool"], r["visible"], qs[s][i][r["visible"]]).tolist()) for s in SEEDS}
                St = {s: set(sys_top[(kind, r["path"], r["draw"], s)].tolist()) for s in SEEDS}
                for s in SEEDS:
                    if len(Qt[s] & T) != int(saved[s].loc[(kind, r["path"], r["draw"])]):
                        qf_mismatch += 1
                row = dict(condition=kind, fold=k, path=r["path"], group=r["group"], draw=r["draw"], den=r["den"])
                for kind_name, pairs, A, B in (("qq", list(combinations(SEEDS, 2)), Qt, Qt),
                                               ("ss", list(combinations(SEEDS, 2)), St, St),
                                               ("qs", [(s, s) for s in SEEDS], Qt, St)):
                    ov = [len(A[a] & B[b]) for a, b in pairs]
                    un = [len((A[a] | B[b]) & T) / r["den"] for a, b in pairs]
                    row[f"overlap_{kind_name}"] = float(np.mean(ov))
                    row[f"union_{kind_name}"] = float(np.mean(un))
                    for (a, b), o, u in zip(pairs, ov, un):
                        row[f"overlap_{kind_name}_{a}_{b}"] = o
                        row[f"union_{kind_name}_{a}_{b}"] = u
                row["qf_only_hits"] = float(np.mean([len((Qt[s] - St[s]) & T) for s in SEEDS]))
                row["sys_only_hits"] = float(np.mean([len((St[s] - Qt[s]) & T) for s in SEEDS]))
                row["qf_recall"] = float(np.mean([len(Qt[s] & T) / r["den"] for s in SEEDS]))
                row["sys_recall"] = float(np.mean([len(St[s] & T) / r["den"] for s in SEEDS]))
                out.append(row)
        del rows
        print(f"fold {k} done", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "rows.csv", index=False)

    res = {"checks": checks, "qf_sum_hit_mismatches_vs_step_b": qf_mismatch, "by_condition": {}}
    for cond, g in df.groupby("condition"):
        per = g.groupby(["path", "group"], as_index=False).mean(numeric_only=True)
        block = {"pathways": int(len(per))}
        for col in ("overlap_qq", "overlap_ss", "overlap_qs", "qf_only_hits", "sys_only_hits"):
            block[col] = round(float(per[col].mean()), 3)
        for col in ("union_qq", "union_ss", "union_qs", "qf_recall", "sys_recall"):
            block[col] = round(100 * float(per[col].mean()), 2)
        per["contrast"] = per["union_qs"] - per["union_ss"]
        block["primary_contrast_qs_minus_ss"] = interval(per["contrast"], per["group"])
        per["c_qq"] = per["union_qq"] - per["union_ss"]
        block["secondary_qq_minus_ss"] = interval(per["c_qq"], per["group"])
        res["by_condition"][cond] = block
    hard = res["by_condition"]["hard"]["primary_contrast_qs_minus_ss"]
    res["decision"] = {"rule": "build the combiner only if the primary contrast >= +1.0 point and its 95% lower end > 0",
                       "build_combiner": bool(hard["estimate"] >= 1.0 and hard["ci95"][0] > 0)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
