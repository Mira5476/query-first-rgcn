"""OVERLAP_PLAN.md amendment 3 (post hoc): size-matched member rates, and a cross-fitted learned combiner.

    python3 amend3.py
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import json
import sys

import numpy as np
import pandas as pd
import torch

import qf as Q
from overlap import P29, SEEDS, interval
from overlap2 import KIND, load_sum_model
from step_a import raw_scores

from pathway_completion import fusion  # noqa: E402  (the team's combiner, unchanged)
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "overlap"
BUCKETS = ((1, 5), (6, 10), (11, 20))
BOOT = dict(resamples=5000, seed=20261119)


def order_of(kg, ids, s):
    return np.lexsort((kg.tie[ids], -np.asarray(s, dtype=np.float64)))


def ratio_boot(groups, pairs):
    """pairs: list of (members, picks) arrays. Pooled rates and, for two pairs, their difference."""
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    sums = [(np.bincount(inv, weights=m, minlength=len(uniq)), np.bincount(inv, weights=p, minlength=len(uniq))) for m, p in pairs]
    ix = np.random.default_rng(BOOT["seed"]).integers(len(uniq), size=(BOOT["resamples"], len(uniq)))
    est = [sm.sum() / sp.sum() for sm, sp in sums]
    boots = [sm[ix].sum(1) / sp[ix].sum(1) for sm, sp in sums]
    q = lambda b: [float(np.quantile(b, x)) for x in (0.01, 0.025, 0.975, 0.99)]  # noqa: E731
    out = {"rates": [round(float(e), 4) for e in est], "rate_ci95": [[round(v, 4) for v in q(b)[1:3]] for b in boots]}
    if len(pairs) == 2:
        d = boots[0] - boots[1]
        qq = q(d)
        out["difference"] = {"estimate": float(est[0] - est[1]), "ci95": qq[1:3], "ci98_nominal": [qq[0], qq[3]]}
    return out


def main():
    torch.set_num_threads(2)
    kg = Q.D.load()
    z = np.load(P29)
    Tn = Q.text_matrix(kg, shuffled=False).numpy()
    qrows = []  # one per (condition, query, seed)
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        nets = {s: load_sum_model(k, s) for s in SEEDS}
        for name, kind in KIND.items():
            sc = {s: raw_scores(nets[s], rows[name]) for s in SEEDS}
            for i, r in enumerate(rows[name]):
                vis = r["visible"]
                ids = r["pool"][vis]
                y = r["target"][vis]
                sim = np.sort(Tn[ids] @ Tn[r["clues"]].T, axis=1)[:, ::-1][:, :4].mean(1)
                for s in SEEDS:
                    qrows.append(dict(condition=kind, fold=k, path=r["path"], group=r["group"], draw=r["draw"], seed=s,
                                      den=r["den"], ids=ids, y=y, sys=z[f"{k}|{s}|{kind}|{r['path']}|{r['draw']}"],
                                      qf=sc[s][i][vis], sim=sim))
        del rows
        print(f"fold {k} scored", flush=True)

    # ---------------- 1. size-matched member rates ----------------
    recs = []
    for q in qrows:
        so = order_of(kg, q["ids"], q["sys"])
        sys_top = set(so[:20].tolist())
        for src in ("qf", "sim"):
            oo = order_of(kg, q["ids"], q[src])
            novel = [(rank + 1, j) for rank, j in enumerate(oo[:20]) if j not in sys_top]
            kk = len(novel)
            nxt = so[20:20 + kk]
            outside = np.setdiff1d(np.arange(len(q["ids"])), so[:20])
            seed = 779 if src == "qf" else 780
            rnd = np.random.default_rng([seed, int(q["path"]), int(q["draw"]), q["seed"]]).choice(outside, min(kk, len(outside)), replace=False)
            row = dict(src=src, condition=q["condition"], path=q["path"], group=q["group"], draw=q["draw"], seed=q["seed"], k=kk,
                       a_m=int(sum(q["y"][j] for _, j in novel)), b_m=int(q["y"][nxt].sum()), b_p=len(nxt),
                       c_m=int(q["y"][rnd].sum()), c_p=len(rnd))
            for lo, hi in BUCKETS:
                sel = [j for rank, j in novel if lo <= rank <= hi]
                row[f"a_m_{lo}_{hi}"], row[f"a_p_{lo}_{hi}"] = int(sum(q["y"][j] for j in sel)), len(sel)
            recs.append(row)
    sm = pd.DataFrame(recs)
    sm.to_csv(OUT / "rows_size_matched_posthoc.csv", index=False)
    size_res = {}
    for (src, cond), g in sm.groupby(["src", "condition"]):
        block = {"mean_k": round(float(g.k.mean()), 3)}
        ab = ratio_boot(g.group, [(g.a_m, g.k), (g.b_m, g.b_p)])
        block["a_new_picks"] = {"rate": ab["rates"][0], "ci95": ab["rate_ci95"][0]}
        block["b_system_next_ranks"] = {"rate": ab["rates"][1], "ci95": ab["rate_ci95"][1]}
        block["a_minus_b"] = ab["difference"]
        cc = ratio_boot(g.group, [(g.c_m, g.c_p)])
        block["c_random_outside"] = {"rate": cc["rates"][0], "ci95": cc["rate_ci95"][0]}
        ac = ratio_boot(g.group, [(g.a_m, g.k), (g.c_m, g.c_p)])
        block["a_minus_c"] = ac["difference"]
        for lo, hi in BUCKETS:
            r = ratio_boot(g.group, [(g[f"a_m_{lo}_{hi}"], g[f"a_p_{lo}_{hi}"])])
            block[f"a_rank_{lo}_{hi}"] = {"rate": r["rates"][0], "ci95": r["rate_ci95"][0], "picks": int(g[f"a_p_{lo}_{hi}"].sum())}
        size_res[f"{src} | {cond}"] = block

    # ---------------- 2. cross-fitted learned combiner ----------------
    arms = {"comb_sys": ("sys",), "comb_sys_qf": ("sys", "qf"), "comb_sys_qf_sim": ("sys", "qf", "sim")}
    feats = {}
    for idx, q in enumerate(qrows):
        tie = kg.tie[q["ids"]]
        for arm, src in arms.items():
            feats[(arm, idx)] = fusion.features({s: q[s] for s in src}, src, tie)
    out = []
    for s in SEEDS:
        for k in range(Q.C.FOLDS):
            train_idx = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
            test_idx = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
            for arm in arms:
                comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in train_idx], [CG.qkey(qrows[i]) for i in train_idx], s)
                for i in test_idx:
                    q = qrows[i]
                    top = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                    out.append(dict(arm=arm, seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                    draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
            for i in test_idx:
                q = qrows[i]
                top = order_of(kg, q["ids"], q["sys"])[:20]
                out.append(dict(arm="system", seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
        print(f"combiner seed {s} done", flush=True)
    cb = pd.DataFrame(out)
    cb.to_csv(OUT / "rows_combiner_posthoc.csv", index=False)
    comb_res = {}
    for cond, g in cb.groupby("condition"):
        per = g.groupby(["arm", "path", "group"], as_index=False).recall.mean()
        wide = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
        block = {a: round(100 * float(wide[a].mean()), 2) for a in ("system", *arms)}
        block["per_seed"] = {a: g[g.arm == a].groupby(["seed", "path"]).recall.mean().groupby("seed").mean().mul(100).round(2).to_dict()
                             for a in ("system", *arms)}
        for a, b in (("comb_sys_qf", "system"), ("comb_sys_qf", "comb_sys"), ("comb_sys", "system"),
                     ("comb_sys_qf_sim", "system"), ("comb_sys_qf_sim", "comb_sys_qf")):
            block[f"{a} - {b}"] = interval(wide[a] - wide[b], wide.group)
        comb_res[cond] = block
    h = comb_res["hard"]["comb_sys_qf - system"]
    res = {"size_matched": size_res, "combiner": comb_res,
           "combiner_reading": {"rule": "team's P25 rule: comb_sys_qf beats the system alone by >= 1.0 point, 95% interval above zero",
                                "meets_rule": bool(h["estimate"] >= 1.0 and h["ci95"][0] > 0),
                                "interval_above_zero": bool(h["ci95"][0] > 0)}}
    (OUT / "results_amend3_posthoc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
