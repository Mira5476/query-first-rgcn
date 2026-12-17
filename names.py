"""NAMES_PLAN.md: what is the name signal? No training of any network; combiners are the team's fusion.py.

    python3 names.py
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import json
import re
import sys

import numpy as np
import pandas as pd
import torch

import qf as Q
from amend3 import order_of
from overlap import P29, SEEDS, interval
from overlap2 import KIND, load_sum_model
from step_a import raw_scores

from pathway_completion import fusion  # noqa: E402
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "overlap"
PLACEHOLDER = re.compile(r"^(C\d+orf\d+|FAM\d|KIAA\d|LOC\d)")


def main():
    torch.set_num_threads(1)
    kg = Q.D.load()
    names = pd.read_csv(TEAM_ROOT / "data" / "node_names.csv")
    nm = dict(zip(names["index"], names["name"]))
    sym = np.array([str(nm[int(c)]) for c in kg.cand])
    prefix = np.array([re.match(r"^[A-Za-z]*", s).group(0).upper() for s in sym])
    is_ph = np.array([bool(PLACEHOLDER.match(s)) for s in sym])
    z = np.load(P29)
    Tn = Q.text_matrix(kg, shuffled=False).numpy()
    qrows = []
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
                pre = (prefix[ids][:, None] == prefix[r["clues"]][None, :]).sum(1).astype(float)
                hidden_all = np.setdiff1d(kg.member[r["u"]].indices, Q.D.make_query(kg, r["u"], r["draw"], "clean" if kind == "clean" else "hard").excluded)
                for s in SEEDS:
                    qrows.append(dict(condition=kind, fold=k, path=r["path"], group=r["group"], draw=r["draw"], seed=s, den=r["den"],
                                      ids=ids, y=y, sys=z[f"{k}|{s}|{kind}|{r['path']}|{r['draw']}"], qf=sc[s][i][vis], sim=sim,
                                      prefix=pre, n_hidden_ph=int(is_ph[hidden_all].sum()), n_hidden=len(hidden_all)))
        del rows
        print(f"fold {k} scored", flush=True)

    # b. placeholder split of sapbert_sim's new hits, and the prefix rule's own recall
    ph, own = [], []
    for q in qrows:
        sys_top = set(order_of(kg, q["ids"], q["sys"])[:20].tolist())
        sim_top = order_of(kg, q["ids"], q["sim"])[:20]
        new_hits = [j for j in sim_top if j not in sys_top and q["y"][j]]
        ph.append(dict(condition=q["condition"], seed=q["seed"], new_hits=len(new_hits),
                       new_hits_placeholder=int(sum(is_ph[q["ids"][j]] for j in new_hits)),
                       hidden=q["n_hidden"], hidden_placeholder=q["n_hidden_ph"]))
        if q["seed"] == SEEDS[0]:
            top = order_of(kg, q["ids"], q["prefix"])[:20]
            own.append(dict(condition=q["condition"], path=q["path"], group=q["group"], recall=float(q["y"][top].sum()) / q["den"]))
    phd = pd.DataFrame(ph)
    ownd = pd.DataFrame(own)

    # a. combiners
    arms = {"comb_sys_qf": ("sys", "qf"), "comb_sys_qf_sim": ("sys", "qf", "sim"), "comb_sys_qf_prefix": ("sys", "qf", "prefix")}
    feats = {(a, i): fusion.features({s: q[s] for s in src}, src, kg.tie[q["ids"]]) for i, q in enumerate(qrows) for a, src in arms.items()}
    out = []
    for s in SEEDS:
        for k in range(Q.C.FOLDS):
            tr = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
            te = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
            for arm in arms:
                comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in tr], [CG.qkey(qrows[i]) for i in tr], s)
                for i in te:
                    q = qrows[i]
                    top = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                    out.append(dict(arm=arm, seed=s, condition=q["condition"], path=q["path"], group=q["group"], draw=q["draw"],
                                    recall=float(q["y"][top].sum()) / q["den"]))
            for i in te:
                q = qrows[i]
                top = order_of(kg, q["ids"], q["sys"])[:20]
                out.append(dict(arm="system", seed=s, condition=q["condition"], path=q["path"], group=q["group"], draw=q["draw"],
                                recall=float(q["y"][top].sum()) / q["den"]))
        print(f"combiners seed {s} done", flush=True)
    cb = pd.DataFrame(out)
    cb.to_csv(OUT / "rows_names.csv", index=False)
    prev = pd.read_csv(OUT / "rows_combiner_posthoc.csv")
    key = ["arm", "seed", "condition", "path", "draw"]
    m = cb[cb.arm.isin(["comb_sys_qf", "comb_sys_qf_sim", "system"])].merge(prev, on=key, suffixes=("", "_prev"))
    res = {"reproduces_amendment3_rows": bool(len(m) == 3 * 3 * 2 * 2984 and np.allclose(m.recall, m.recall_prev)), "by_condition": {}}
    for cond, g in cb.groupby("condition"):
        per = g.groupby(["arm", "path", "group"], as_index=False).recall.mean()
        w = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
        blk = {a: round(100 * float(w[a].mean()), 2) for a in ("system", *arms)}
        blk["prefix_rule_recall20"] = round(100 * float(ownd[ownd.condition == cond].groupby("path").recall.mean().mean()), 2)
        for a, b in (("comb_sys_qf_prefix", "system"), ("comb_sys_qf_prefix", "comb_sys_qf"), ("comb_sys_qf_sim", "system"),
                     ("comb_sys_qf_sim", "comb_sys_qf_prefix")):
            blk[f"{a} - {b}"] = interval(w[a] - w[b], w.group)
        # share of the SapBERT gain reproduced by the prefix rule: ratio of mean differences, group bootstrap
        num = (w["comb_sys_qf_prefix"] - w["system"]).to_numpy()
        den = (w["comb_sys_qf_sim"] - w["system"]).to_numpy()
        uniq, inv = np.unique(w.group.to_numpy(), return_inverse=True)
        sn, sd, cnt = (np.bincount(inv, weights=x, minlength=len(uniq)) for x in (num, den, np.ones_like(num)))
        ix = np.random.default_rng(20261119).integers(len(uniq), size=(5000, len(uniq)))
        boot = sn[ix].sum(1) / sd[ix].sum(1)
        blk["share_of_sapbert_gain_reproduced_by_prefix"] = {"estimate": float(num.sum() / den.sum()),
                                                              "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
        p = phd[phd.condition == cond]
        blk["placeholder"] = {"sapbert_new_hits": int(p.new_hits.sum()), "of_which_placeholder": int(p.new_hits_placeholder.sum()),
                              "hidden_members": int(p.hidden.sum()), "of_which_placeholder_hidden": int(p.hidden_placeholder.sum())}
        res["by_condition"][cond] = blk
    (OUT / "results_names.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
