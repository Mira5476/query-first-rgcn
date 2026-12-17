"""OVERLAP_PLAN.md amendment 2: does a third, text-based model add hidden members beyond qf_sum + system?

    python3 overlap2.py

Phase 1 checks that rescoring the saved qf_text and qf_text_shuffled checkpoints reproduces every recorded
per-query hit count, and stops if not. Phase 2 computes the three-list unions. No training.
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch

import qf as Q
import qf2
from overlap import P29, SEEDS, interval, top20
from step_a import raw_scores

OUT = Q.OUT.parent / "overlap"
KIND = {"test_hard": "hard", "test_clean": "clean"}
NEXT = {11: 17, 17: 31, 31: 11}
TEXT_ARMS = ("qf_text", "qf_text_shuffled")


def load_text_model(arm, k, s, T):
    m = json.loads((Q.OUT / "runs" / f"{arm}_fold{k}_seed{s}.json").read_text())
    ck = Q.OUT / "runs" / f"{arm}_fold{k}_seed{s}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
    torch.manual_seed(s)
    net = Q.QueryFirst(T)
    net.load_state_dict(torch.load(ck), strict=False)
    return net.eval()


def load_sum_model(k, s):
    m = json.loads((qf2.OUT / f"qf_sum_fold{k}_seed{s}.json").read_text())
    ck = qf2.OUT / f"qf_sum_fold{k}_seed{s}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
    net = qf2.make_model("qf_sum", s)
    net.load_state_dict(torch.load(ck))
    return net.eval()


def main():
    torch.set_num_threads(2)
    kg = Q.D.load()
    T = {"qf_text": Q.text_matrix(kg, shuffled=False), "qf_text_shuffled": Q.text_matrix(kg, shuffled=True)}
    Tn = T["qf_text"].numpy()
    z = np.load(P29)
    saved = {(a, s): pd.read_csv(Q.OUT / f"rows_{a}_seed{s}.csv").set_index(["condition", "path", "draw"]).hits
             for a in TEXT_ARMS for s in SEEDS}

    mism = {a: 0 for a in TEXT_ARMS}
    recall_check = {a: [] for a in TEXT_ARMS}
    out = []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        nets = {("qf_sum", s): load_sum_model(k, s) for s in SEEDS}
        for a in TEXT_ARMS:
            for s in SEEDS:
                nets[(a, s)] = load_text_model(a, k, s, T[a])
        for name, kind in KIND.items():
            sc = {key: raw_scores(net, rows[name]) for key, net in nets.items()}
            for i, r in enumerate(rows[name]):
                vis = r["visible"]
                Tset = set(r["pool"][r["target"]].tolist())
                top = {key: set(top20(kg, r["pool"], vis, sc[key][i][vis]).tolist()) for key in nets}
                for a in TEXT_ARMS:  # phase-1 check, per query and seed
                    for s in SEEDS:
                        h = len(top[(a, s)] & Tset)
                        recall_check[a].append(dict(condition=kind, path=r["path"], draw=r["draw"], seed=s, recall=h / r["den"]))
                        if h != int(saved[(a, s)].loc[(kind, r["path"], r["draw"])]):
                            mism[a] += 1
                for s in SEEDS:
                    top[("system", s)] = set(top20(kg, r["pool"], vis, z[f"{k}|{s}|{kind}|{r['path']}|{r['draw']}"]).tolist())
                ids = r["pool"][vis]
                sims = Tn[ids] @ Tn[r["clues"]].T
                sim_score = np.sort(sims, axis=1)[:, ::-1][:, :4].mean(1)
                sim_top = set(top20(kg, r["pool"], vis, sim_score).tolist())
                row = dict(condition=kind, fold=k, path=r["path"], u=r["u"], group=r["group"], draw=r["draw"], den=r["den"])
                acc = {key: [] for key in ("ctrl", "qf_text", "qf_text_shuffled", "sapbert_sim")}
                uq = {key: [] for key in acc}
                for s in SEEDS:
                    base = top[("qf_sum", s)] | top[("system", s)]
                    thirds = {"ctrl": top[("qf_sum", NEXT[s])], "qf_text": top[("qf_text", s)],
                              "qf_text_shuffled": top[("qf_text_shuffled", s)], "sapbert_sim": sim_top}
                    for key, third in thirds.items():
                        acc[key].append(len((base | third) & Tset) / r["den"])
                        uq[key].append(len((third - base) & Tset))
                for key in acc:
                    row[f"union_{key}"] = float(np.mean(acc[key]))
                    row[f"unique_{key}"] = float(np.mean(uq[key]))
                row["sapbert_sim_recall"] = len(sim_top & Tset) / r["den"]
                out.append(row)
        del rows
        print(f"fold {k} done; mismatches so far {mism}", flush=True)

    checks = {"hit_mismatches": mism}
    for a in TEXT_ARMS:
        rc = pd.DataFrame(recall_check[a])
        checks[f"{a}_recall"] = {c: round(float(100 * g.groupby("path").recall.mean().mean()), 2) for c, g in rc.groupby("condition")}
    checks["passed"] = bool(all(v == 0 for v in mism.values()) and checks["qf_text_recall"]["hard"] == 34.61)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks_text.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    if not checks["passed"]:
        print("A check failed; stopping before any union figure.")
        sys.exit(1)

    df = pd.DataFrame(out)
    df.to_csv(OUT / "rows_text.csv", index=False)
    res = {"checks": checks, "by_condition": {}}
    names = pd.read_csv(TEAM_ROOT / "data" / "node_names.csv")
    name_of = dict(zip(names["index"], names["name"])) if {"index", "name"} <= set(names.columns) else {}
    for cond, g in df.groupby("condition"):
        per = g.groupby(["path", "u", "group"], as_index=False).mean(numeric_only=True)
        block = {"pathways": int(len(per))}
        for key in ("ctrl", "qf_text", "qf_text_shuffled", "sapbert_sim"):
            block[f"union_{key}"] = round(100 * float(per[f"union_{key}"].mean()), 2)
            block[f"unique_hits_{key}"] = round(float(per[f"unique_{key}"].mean()), 3)
        block["sapbert_sim_recall20"] = round(100 * float(per["sapbert_sim_recall"].mean()), 2)
        block["primary_qf_text_minus_ctrl"] = interval(per["union_qf_text"] - per["union_ctrl"], per["group"])
        block["secondary_qf_text_minus_shuffled"] = interval(per["union_qf_text"] - per["union_qf_text_shuffled"], per["group"])
        block["secondary_sapbert_sim_minus_ctrl"] = interval(per["union_sapbert_sim"] - per["union_ctrl"], per["group"])
        block["secondary_shuffled_minus_ctrl"] = interval(per["union_qf_text_shuffled"] - per["union_ctrl"], per["group"])
        per["gain"] = per["union_qf_text"] - per["union_ctrl"]
        top10 = per.sort_values("gain", ascending=False).head(10)
        block["top10_text_gain"] = [dict(path=int(t.path), name=str(name_of.get(int(t.path), "")), size=int(kg.sizes[int(t.u)]),
                                         gain_points=round(100 * float(t.gain), 2)) for t in top10.itertuples()]
        block["pathways_gain_pos_neg_zero"] = [int((per.gain > 1e-12).sum()), int((per.gain < -1e-12).sum()),
                                               int((per.gain.abs() <= 1e-12).sum())]
        res["by_condition"][cond] = block
    h = res["by_condition"]["hard"]["primary_qf_text_minus_ctrl"]
    res["decision"] = {"rule": "include qf_text only if the primary contrast >= +1.0 point and its 95% lower end > 0",
                       "include_qf_text": bool(h["estimate"] >= 1.0 and h["ci95"][0] > 0)}
    (OUT / "results_text.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
