"""NAMES256_PLAN.md: names on the team's 256-candidate lists (no network training).

    python3 names256.py
"""

from __future__ import annotations
from settings import TEAM_ROOT, DATA  # noqa: E402,F401  (paths; puts the team package on sys.path)

import json
import pickle
import re
import sys

import numpy as np
import pandas as pd
import torch

import qf as Q
from amend3 import order_of
from overlap import SEEDS, interval
from parity1 import load40
from step_a import raw_scores
from team_compare import RECORDED

from pathway_completion import fusion  # noqa: E402
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "names256"
P31 = str(DATA / "p31_systemB_scores.npz")
KINDS = ("hard", "clean")


def graph_row(kg, u, draw, kind, k, pool):
    """The team's local-graph recipe around the inputs and a given candidate list."""
    q = Q.D.make_query(kg, u, draw, kind)
    m = kg.masked_membership(u, (k,))
    proteins = np.r_[q.clues, pool]
    n = len(proteins)
    go = kg.G[proteins].tocoo()
    ppi = kg.P[proteins][:, proteins].tocoo()
    terms, term_index = np.unique(go.col, return_inverse=True)
    bg = m[:, proteins].tocoo()
    pathways, path_index = np.unique(bg.row, return_inverse=True)
    t = np.concatenate([
        np.stack([n + 1 + len(terms) + path_index, 1 + bg.col, np.zeros(bg.nnz, int)], 1),
        np.stack([1 + ppi.row, 1 + ppi.col, np.ones(ppi.nnz, int)], 1),
        np.stack([1 + go.row, n + 1 + term_index, np.full(go.nnz, 2, int)], 1),
        np.array([[0, 1 + i, 0] for i in range(Q.C.N_CLUES)])]).astype(np.int64)
    visible = ~np.isin(pool, q.excluded)
    return dict(n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n, proteins=proteins, pool=pool, clues=q.clues,
                src=np.r_[t[:, 0], t[:, 1]], dst=np.r_[t[:, 1], t[:, 0]], rel=np.r_[t[:, 2], t[:, 2] + 3].astype(np.int8),
                visible=visible, target=np.isin(pool, q.truth) & visible, den=q.hidden)


def main():
    torch.set_num_threads(2)
    kg = Q.D.load()
    z = np.load(P31)
    rec = pd.read_csv(RECORDED)
    rec = rec[rec.arm == "motif_rules_evidence_256"].set_index(["seed", "condition", "path", "draw"]).hits
    # fixed 6 Dec 2026 (AUDIT_DUPLICATES.md): one entry per pathway; the recorded run listed each pathway once per draw
    test_u = {k: sorted({int(u) for u, d in Q.D.training_queries(kg) if kg.folds[u] == k}) for k in range(5)}
    queries = [(k, u, d) for k in range(5) for u, d in Q.D.training_queries(kg) if kg.folds[u] == k]

    # ---------------- gate: reproduce system B per query ----------------
    mism, gate_rows = 0, []
    for k, u, d in queries:
        path = int(kg.ids[u])
        for kind in KINDS:
            lab = z[f"{k}|11|labels|{kind}|{path}|{d}"]
            ids, y = lab[0], lab[1].astype(bool)
            den = Q.D.make_query(kg, u, d, kind).hidden
            for s in SEEDS:
                top = order_of(kg, ids, z[f"{k}|{s}|B|{kind}|{path}|{d}"])[:20]
                hits = int(y[top].sum())
                want = int(rec.loc[(s, kind, path, d)])
                mism += hits != want
                gate_rows.append(dict(seed=s, condition=kind, path=path, draw=d, hits=hits, recall=hits / den))
    g = pd.DataFrame(gate_rows)
    gate = {"queries": int(len(g)), "hit_mismatches": int(mism),
            "levels": {c: round(float(100 * x.groupby("path").recall.mean().mean()), 2) for c, x in g.groupby("condition")}}
    gate["passed"] = bool(mism == 0 and len(g) == 2984 * 3 * 2 and gate["levels"] == {"clean": 49.75, "hard": 46.14})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1), flush=True)
    if not gate["passed"]:
        print("The gate failed; stopping.")
        sys.exit(1)

    # ---------------- inputs on the 256 lists ----------------
    names = pd.read_csv(TEAM_ROOT / "data" / "node_names.csv")
    nm = dict(zip(names["index"], names["name"]))
    prefix = np.array([re.match(r"^[A-Za-z]*", str(nm[int(c)])).group(0).upper() for c in kg.cand])
    Tn = Q.text_matrix(kg, shuffled=False).numpy()
    qrows, label_mismatch = [], 0
    cache = OUT / "qrows.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            qrows, label_mismatch = pickle.load(f)
    for k in ([] if cache.exists() else range(5)):
        nets = {s: load40(k, s) for s in SEEDS}
        for kind in KINDS:
            rows = []
            for u in test_u[k]:
                for d in Q.C.TRAIN_DRAWS:
                    path = int(kg.ids[u])
                    lab = z[f"{k}|11|labels|{kind}|{path}|{d}"]
                    r = graph_row(kg, u, d, kind, k, lab[0].astype(np.int64))
                    label_mismatch += int((r["target"] != lab[1].astype(bool)).any() or not r["visible"].all())
                    r.update(u=u, path=path, group=int(kg.groups[u]), draw=d, fold=k)
                    rows.append(r)
            qf = {s: raw_scores(nets[s], rows) for s in SEEDS}
            for i, r in enumerate(rows):
                ids = r["pool"]
                sim = np.sort(Tn[ids] @ Tn[r["clues"]].T, axis=1)[:, ::-1][:, :4].mean(1)
                pre = (prefix[ids][:, None] == prefix[r["clues"]][None, :]).sum(1).astype(float)
                for s in SEEDS:
                    qrows.append(dict(condition=kind, fold=k, path=r["path"], group=r["group"], draw=r["draw"], seed=s, den=r["den"],
                                      ids=ids, y=r["target"], sys=z[f"{k}|{s}|B|{kind}|{r['path']}|{r['draw']}"].astype(np.float64),
                                      sim=sim, prefix=pre, qf40=qf[s][i]))
        print(f"fold {k} inputs built", flush=True)
    if not cache.exists():
        with open(cache, "wb") as f:
            pickle.dump((qrows, label_mismatch), f)
    if label_mismatch:
        print(f"candidate labels differ from P31's on {label_mismatch} queries; stopping.")
        sys.exit(1)

    # ---------------- combiners ----------------
    arms = {"comb_sys": ("sys",), "A": ("sys", "sim"), "B": ("sys", "sim", "prefix"), "C": ("sys", "sim", "prefix", "qf40")}
    feats = {(a, i): fusion.features({x: q[x] for x in src}, src, kg.tie[q["ids"]]) for i, q in enumerate(qrows) for a, src in arms.items()}
    out = []
    for s in SEEDS:
        for k in range(5):
            tr = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
            te = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
            for arm in arms:
                comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in tr], [CG.qkey(qrows[i]) for i in tr], s)
                for i in te:
                    q = qrows[i]
                    top = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                    out.append(dict(arm=arm, seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                    draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
            for i in te:
                q = qrows[i]
                top = order_of(kg, q["ids"], q["sys"])[:20]
                out.append(dict(arm="system", seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
        print(f"combiners seed {s} done", flush=True)
    cb = pd.DataFrame(out)
    cb.to_csv(OUT / "rows.csv", index=False)

    res = {"gate": gate, "candidate_label_mismatches": label_mismatch, "by_condition": {}}
    for cond, gq in cb.groupby("condition"):
        per = gq.groupby(["arm", "path", "group"], as_index=False).recall.mean()
        w = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
        blk = {a: round(100 * float(w[a].mean()), 2) for a in ("system", *arms)}
        blk["per_seed"] = {a: gq[gq.arm == a].groupby(["seed", "path"]).recall.mean().groupby("seed").mean().mul(100).round(2).to_dict()
                           for a in ("system", *arms)}
        for a, b in (("B", "system"), ("A", "system"), ("C", "system"), ("B", "A"), ("C", "B"),
                     ("comb_sys", "system"), ("A", "comb_sys"), ("B", "comb_sys"), ("C", "comb_sys")):
            blk[f"{a} - {b}"] = interval(w[a] - w[b], w.group)
        res["by_condition"][cond] = blk
    h = res["by_condition"]["hard"]["B - system"]
    lo, hi, est = h["ci95"][0], h["ci95"][1], h["estimate"]
    verdict = ("adopt" if est >= 1.0 and lo > 0 else "positive, below the team's threshold" if lo > 0
               else "a loss" if hi < 0 else "no gain shown")
    c = res["by_condition"]["clean"]["B - system"]
    res["verdict"] = {"primary_B_minus_system_hard": verdict, "clean_safeguard_loss_flag": bool(c["ci95"][1] < 0)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    for cond, blk in res["by_condition"].items():
        print("==", cond, {a: blk[a] for a in ("system", *arms)})
        for key, v in blk.items():
            if " - " in key:
                print(f"   {key:16s} {v['estimate']:+6.2f} 95% [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] 98% [{v['ci98_nominal'][0]:+.2f}, {v['ci98_nominal'][1]:+.2f}]")
    print("verdict:", res["verdict"])


if __name__ == "__main__":
    main()
