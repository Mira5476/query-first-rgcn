"""PARITY_PLAN.md amendment 1: gate (exact rules_only reproduction), then arm A (qf_sum_40 + rules) against recorded B.

    python3 parity1.py build HELD          HELD like 0 or 1-3; builds that held set's rows (no training)
    python3 parity1.py gate                1 thread; stops on any hit mismatch
    python3 parity1.py arm_a               2 threads; then the comparison with recorded motif_rules
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import hashlib
import json
import pickle
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import torch

import qf as Q
import qf2
import qf3
from overlap import interval
from team_compare import RECORDED

from pathway_completion import fusion  # noqa: E402
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "parity"
SEEDS = (11, 17, 31)
SINGLE = [(f,) for f in range(5)]
PAIRS = list(combinations(range(5), 2))


def tag(held):
    return "-".join(map(str, held))


def recall_at_k(score, tie, target, hidden, k=20):
    """The team's evaluate.recall_at_k."""
    top = np.lexsort((tie, -np.asarray(score, dtype=np.float64)))[:k]
    hits = int(target[top].sum())
    return hits, hits / hidden


def build_row(kg, u, draw, condition, held):
    """The team's build_row (graph recipe as backbone.query_graph), with MOTIF's views left out."""
    q = Q.D.make_query(kg, u, draw, "clean" if condition == "clean" else "hard")
    m = kg.masked_membership(u, held)
    r = Q.R.retrieve(kg, q.clues, m)
    pool = r["pool"]
    proteins = np.r_[q.clues, pool]
    n = len(proteins)
    go = kg.G[proteins].tocoo()
    ppi = kg.P[proteins][:, proteins].tocoo()
    terms, term_index = np.unique(go.col, return_inverse=True)
    bg = m[:, proteins].tocoo()
    pathways, path_index = np.unique(bg.row, return_inverse=True)
    triples = np.concatenate([
        np.stack([n + 1 + len(terms) + path_index, 1 + bg.col, np.zeros(bg.nnz, int)], 1),
        np.stack([1 + ppi.row, 1 + ppi.col, np.ones(ppi.nnz, int)], 1),
        np.stack([1 + go.row, n + 1 + term_index, np.full(go.nnz, 2, int)], 1),
        np.array([[0, 1 + i, 0] for i in range(Q.C.N_CLUES)])]).astype(np.int64)
    visible = ~np.isin(pool, q.excluded)
    vis = np.flatnonzero(visible)
    return dict(u=int(u), fold=int(kg.folds[int(u)]), path=int(kg.ids[u]), group=int(kg.groups[u]), draw=draw,
                condition=condition, n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n, proteins=proteins, pool=pool,
                clues=q.clues, src=np.r_[triples[:, 0], triples[:, 1]], dst=np.r_[triples[:, 1], triples[:, 0]],
                rel=np.r_[triples[:, 2], triples[:, 2] + 3].astype(np.int8), visible=visible,
                target=np.isin(pool, q.truth) & visible, den=q.hidden,
                # the team's _record: visible candidates, rule scores as 32-bit floats, tie key
                rec_vote=r["vote"][pool].astype(np.float32)[vis], rec_walk=r["walk"][pool].astype(np.float32)[vis],
                rec_tie=kg.tie[pool[vis]], rec_target=(np.isin(pool, q.truth) & visible)[vis])


def build(held):
    kg = Q.D.load()
    out = {"hard": []}
    if len(held) == 1:
        out["clean"] = []
    for u, d in Q.D.training_queries(kg):  # pathway-major, as the team's _score_held
        if kg.folds[u] in held:
            out["hard"].append(build_row(kg, u, d, "hard", held))
            if len(held) == 1:
                out["clean"].append(build_row(kg, u, d, "clean", held))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"held{tag(held)}.pkl", "wb") as f:
        pickle.dump(out, f)
    print("built", tag(held), {k: len(v) for k, v in out.items()}, flush=True)


def load(held):
    with open(OUT / f"held{tag(held)}.pkl", "rb") as f:
        return pickle.load(f)


def inner_records(outer):
    """The team's _crossval_one: folds j != outer ascending, each from held set (j, outer), that fold's queries."""
    recs = []
    for j in range(5):
        if j == outer:
            continue
        recs += [r for r in load(tuple(sorted((j, outer))))["hard"] if r["fold"] == j]
    return recs


def table(r, sources):
    scores = {"vote": r["rec_vote"], "walk": r["rec_walk"], "qf": r.get("rec_qf")}
    return fusion.features({s: scores[s] for s in sources}, sources, r["rec_tie"])


def gate():
    torch.set_num_threads(1)
    rec = pd.read_csv(RECORDED)
    rec = rec[(rec.arm == "rules_only") & (rec.condition == "hard")].set_index(["seed", "path", "draw"]).hits
    rows, mism = [], 0
    for outer in range(5):
        inner = inner_records(outer)
        tests = load((outer,))["hard"]
        for s in SEEDS:
            comb = CG.fit([(table(r, ("vote", "walk")), r["rec_target"]) for r in inner], [CG.qkey(r, s) for r in inner], s, 16, "pairwise")
            for r in tests:
                hits, recall = recall_at_k(comb(table(r, ("vote", "walk"))), r["rec_tie"], r["rec_target"], r["den"])
                want = int(rec.loc[(s, r["path"], r["draw"])])
                mism += hits != want
                rows.append(dict(seed=s, fold=outer, path=r["path"], group=r["group"], draw=r["draw"], hits=hits, recorded=want, recall=recall))
        print(f"gate outer {outer}: mismatches so far {mism}", flush=True)
    df = pd.DataFrame(rows)
    level = round(100 * float(df.groupby("path").recall.mean().mean()), 2)
    res = {"queries": int(len(df)), "hit_mismatches": int(mism), "level": level, "passed": bool(mism == 0 and len(df) == 3 * 2984 and level == 38.63)}
    df.to_csv(OUT / "gate_rows.csv", index=False)
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def load40(k, s):
    m = json.loads((qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.json").read_text())
    ck = qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
    net = qf2.make_model("qf_sum", s)
    net.load_state_dict(torch.load(ck))
    return net.eval()


@torch.no_grad()
def attach_qf(rows, net, chunk=64):
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        s = net(Q.collate(part)).numpy()
        start = 0
        for r in part:
            r["rec_qf"] = s[start:start + len(r["pool"])][np.flatnonzero(r["visible"])].astype(np.float64)
            start += len(r["pool"])


def arm_a():
    gate_res = json.loads((OUT / "gate.json").read_text())
    if not gate_res["passed"]:
        raise SystemExit("the gate did not pass; arm A is not run")
    torch.set_num_threads(2)
    sources = ("qf", "vote", "walk")
    out = []
    for outer in range(5):
        tests = load((outer,))
        inner = inner_records(outer)
        for s in SEEDS:
            by_fold = {}
            for r in inner:
                by_fold.setdefault(r["fold"], []).append(r)
            for j, rs in by_fold.items():
                attach_qf(rs, load40(j, s))  # single-level out of fold: the query's own fold's model
            for name in ("hard", "clean"):
                attach_qf(tests[name], load40(outer, s))
            comb = CG.fit([(table(r, sources), r["rec_target"]) for r in inner], [CG.qkey(r, s) for r in inner], s, 16, "pairwise")
            for name in ("hard", "clean"):
                for r in tests[name]:
                    hits, recall = recall_at_k(comb(table(r, sources)), r["rec_tie"], r["rec_target"], r["den"])
                    out.append(dict(arm="qf40_rules", seed=s, fold=outer, condition=name, path=r["path"], group=r["group"],
                                    draw=r["draw"], hits=hits, recall=recall))
        print(f"arm A outer {outer} done", flush=True)
    a = pd.DataFrame(out)
    a.to_csv(OUT / "arm_a_rows.csv", index=False)
    rec = pd.read_csv(RECORDED)
    b = rec[rec.arm == "motif_rules"][["seed", "condition", "path", "group", "draw", "recall"]].assign(arm="motif_rules")
    cover = {}
    for (s, c), g in b.groupby(["seed", "condition"]):
        mine = a[(a.seed == s) & (a.condition == c)][["path", "draw"]]
        cover[f"{s}|{c}"] = bool(len(g) == len(mine) == len(g.merge(mine, on=["path", "draw"])) == 2984)
    assert all(cover.values()), cover
    rows = pd.concat([a[b.columns], b])
    per = rows.groupby(["arm", "condition", "path", "group"], as_index=False).recall.mean()
    w = per.pivot_table(index=["condition", "path", "group"], columns="arm", values="recall").reset_index()
    res = {"gate": gate_res, "coverage": cover, "by_condition": {}}
    for cond in ("hard", "clean"):
        x = w[w.condition == cond]
        d = interval(x["qf40_rules"] - x["motif_rules"], x.group)
        lo, hi = d["ci95"]
        verdict = "parity" if (lo > -1.0 and hi < 1.0) else ("inconclusive" if lo <= 1.0 and hi >= -1.0 else "difference")
        res["by_condition"][cond] = {
            "A_qf40_rules": round(100 * float(x["qf40_rules"].mean()), 2), "B_motif_rules": round(100 * float(x["motif_rules"].mean()), 2),
            "A_per_seed": a[a.condition == cond].groupby(["seed", "path"]).recall.mean().groupby("seed").mean().mul(100).round(2).to_dict(),
            "A_minus_B": d, "verdict": verdict}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(tuple(int(x) for x in sys.argv[2].split("-")))
    elif cmd == "gate":
        gate()
    else:
        arm_a()
