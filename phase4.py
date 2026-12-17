"""PHASE4_PLAN.md: DepMap co-essentiality (coess) and co-expression (coexp) against the team's P31 system B (256 lists).

    python3 phase4.py
"""
from __future__ import annotations
from settings import DATA  # noqa: E402,F401  (paths; puts the team package on sys.path)

import hashlib, json, pickle, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import qf as Q
from amend3 import order_of, ratio_boot
from overlap import SEEDS, interval
import combiner_guard as CG
from combiner_guard import fusion

OUT = Q.OUT.parent / "phase4"
DEP = DATA / "depmap"
QROWS = Q.OUT.parent / "names256" / "qrows.pkl"
NAMES_DEDUP = Q.OUT.parent / "names256" / "rows_dedup.csv"
MIN_SHARED = 100
SCORES = {"coess": "crispr", "coexp": "expr"}


def load_matrix(kg, name, prep):
    path = DEP / f"{name}_mapped.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prep[name]["mapped_npz_sha256"]
    z = np.load(path)
    pos = {int(c): i for i, c in enumerate(kg.cand)}
    cols = np.array([pos[int(p)] for p in z["protein_index"]])
    X = np.full((z["X"].shape[0], len(kg.cand)), np.nan)
    X[:, cols] = z["X"]
    has = np.zeros(len(kg.cand), bool)
    has[cols] = True
    return X, has


def corr(A, B):
    """Pearson correlations between the columns of A (L x m) and B (L x n), each over the lines where both have values.
    NaN where fewer than MIN_SHARED lines are shared or either profile has no variance there."""
    MA, MB = ~np.isnan(A), ~np.isnan(B)
    A0, B0 = np.where(MA, A, 0.0), np.where(MB, B, 0.0)
    fa, fb = MA.astype(float), MB.astype(float)
    n = fa.T @ fb
    sa, sb = A0.T @ fb, fa.T @ B0
    with np.errstate(divide="ignore", invalid="ignore"):
        va = (A0 ** 2).T @ fb - sa ** 2 / n
        vb = fa.T @ (B0 ** 2) - sb ** 2 / n
        r = (A0.T @ B0 - sa * sb / n) / np.sqrt(va * vb)
    r[(n < MIN_SHARED) | ~(va > 1e-9) | ~(vb > 1e-9)] = np.nan
    return r


def score(X, ids, inputs):
    """Mean of the candidate's four highest correlations with the five inputs (missing counted as 0)."""
    r = np.nan_to_num(corr(X[:, ids], X[:, inputs]), nan=0.0)
    return np.sort(r, axis=1)[:, ::-1][:, :4].mean(1)


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    kg = Q.D.load()
    OUT.mkdir(parents=True, exist_ok=True)
    prep = json.loads((DEP / "prep.json").read_text())
    res = {"plan": "PHASE4_PLAN.md", "data": prep, "checks": {}}

    # query table: the names cache, one copy of each (query, seed)
    with open(QROWS, "rb") as f:
        raw, _ = pickle.load(f)
    first = {}
    for r in raw:
        first.setdefault(CG.qkey(r), r)
    qrows = list(first.values())
    del raw
    CG.assert_unique([CG.qkey(q) for q in qrows], "query-table entries")
    g = pd.DataFrame([dict(condition=q["condition"], path=q["path"],
                           recall=float(q["y"][order_of(kg, q["ids"], q["sys"])[:20]].sum()) / q["den"]) for q in qrows])
    lv = {c: round(float(100 * x.groupby("path").recall.mean().mean()), 2) for c, x in g.groupby("condition")}
    res["checks"]["system_levels"] = lv
    assert lv == {"clean": 49.75, "hard": 46.14} and len(qrows) == 2984 * 2 * 3

    # scores
    u_of = {int(kg.ids[u]): int(u) for u in kg.train}
    mats = {s: load_matrix(kg, f, prep) for s, f in SCORES.items()}
    res["checks"]["coverage"] = {s: int(h.sum()) for s, (_, h) in mats.items()}
    res["checks"]["coverage"]["both"] = int((mats["coess"][1] & mats["coexp"][1]).sum())
    rng = np.random.default_rng(9)
    ok = []
    for s, (X, has) in mats.items():   # check: the vectorised correlation equals numpy.corrcoef on shared lines
        cols = rng.choice(np.flatnonzero(has), 40, replace=False)
        R = corr(X[:, cols[:20]], X[:, cols[20:]])
        for i in range(5):
            for j in range(5):
                a, b = X[:, cols[i]], X[:, cols[20 + j]]
                m = ~np.isnan(a) & ~np.isnan(b)
                ok.append(bool(np.isclose(R[i, j], np.corrcoef(a[m], b[m])[0, 1], atol=1e-9)))
    res["checks"]["correlation_equals_corrcoef"] = f"{sum(ok)} of {len(ok)}"
    assert all(ok)
    scores, members = {}, {}
    for q in qrows:
        if q["seed"] != SEEDS[0]:
            continue
        qq = Q.D.make_query(kg, u_of[q["path"]], q["draw"], q["condition"])
        key = (q["condition"], q["path"], q["draw"])
        scores[key] = {s: score(X, q["ids"], qq.clues) for s, (X, has) in mats.items()}
        scores[key].update({f"{s}_has": mats[s][1][q["ids"]].astype(np.float64) for s in SCORES})
        members[key] = np.setdiff1d(qq.truth, qq.excluded)
    with open(OUT / "scores.pkl", "wb") as f:
        pickle.dump(scores, f)
    print(f"scores built ({time.time() - t0:.0f}s)", res["checks"], flush=True)

    # screen
    recs = []
    for q in qrows:
        key = (q["condition"], q["path"], q["draw"])
        y, ids = q["y"], q["ids"]
        so = order_of(kg, ids, q["sys"])
        sys_top = set(so[:20].tolist())
        outside = np.setdiff1d(np.arange(len(ids)), so[:20])
        for si, s in enumerate(SCORES):
            sc, has = scores[key][s], scores[key][f"{s}_has"] > 0
            topn = order_of(kg, ids, sc)[:20]
            for version, picks in (("data", [t for t in topn if has[t] and t not in sys_top]),
                                   ("literal", [t for t in topn if t not in sys_top])):
                kk = len(picks)
                nxt = so[20:20 + kk]
                rnd = np.random.default_rng([783 if version == "data" else 784, q["path"], q["draw"], q["seed"], si]).choice(
                    outside, min(kk, len(outside)), replace=False)
                recs.append(dict(score=s, version=version, condition=q["condition"], fold=q["fold"], path=q["path"],
                                 group=q["group"], draw=q["draw"], seed=q["seed"], k=kk,
                                 a_m=int(y[picks].sum()) if kk else 0, b_m=int(y[nxt].sum()), b_p=len(nxt),
                                 c_m=int(y[rnd].sum()), c_p=len(rnd)))
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "screen_rows.csv", index=False)
    res["screen"] = {}
    for (s, version, cond), x in df.groupby(["score", "version", "condition"]):
        pick = x[x.k > 0]
        ab = ratio_boot(pick.group, [(pick.a_m, pick.k), (pick.b_m, pick.b_p)])
        ac = ratio_boot(pick.group, [(pick.a_m, pick.k), (pick.c_m, pick.c_p)])
        res["screen"][f"{s}|{version}|{cond}"] = {
            "query_seeds": int(len(x)), "with_k0": int((x.k == 0).sum()), "share_k_ge_1": float((x.k > 0).mean()),
            "mean_k": float(x.k.mean()), "a_new_picks": ab["rates"][0], "b_system_next": ab["rates"][1],
            "c_random": ac["rates"][1], "a_minus_b": ab["difference"], "a_minus_c": ac["difference"],
            "passes": bool(ab["difference"]["ci95"][0] > 0)}
    passing = [s for s in SCORES if res["screen"][f"{s}|data|hard"]["passes"]]
    res["passing"] = passing
    print("screen done; passing (hard):", passing, f"({time.time() - t0:.0f}s)", flush=True)

    if passing:
        for q in qrows:
            key = (q["condition"], q["path"], q["draw"])
            q.update({s: scores[key][s] for s in SCORES})
            q.update({f"{s}_has": scores[key][f"{s}_has"] for s in SCORES})
        extra = [x for s in passing for x in (s, f"{s}_has")]
        arms = {"comb_sys": ("sys",), "A": ("sys", "sim"),
                "sys+" + "+".join(passing): ("sys", *extra), "sys+sim+" + "+".join(passing): ("sys", "sim", *extra)}
        if len(passing) == 2:   # secondary: single-score arms
            for s in passing:
                arms[f"sys+{s}"] = ("sys", s, f"{s}_has")
                arms[f"sys+sim+{s}"] = ("sys", "sim", s, f"{s}_has")
        feats = {(a, i): fusion.features({x: q[x] for x in src}, src, kg.tie[q["ids"]]) for i, q in enumerate(qrows)
                 for a, src in arms.items()}
        out, tops = [], {}
        for s in SEEDS:
            for k in range(5):
                tr = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
                te = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
                for arm in arms:
                    comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in tr], [CG.qkey(qrows[i]) for i in tr], s)
                    for i in te:
                        q = qrows[i]
                        topn = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                        tops[(arm, i)] = q["ids"][topn]
                        out.append(dict(arm=arm, seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                        draw=q["draw"], recall=float(q["y"][topn].sum()) / q["den"]))
                for i in te:
                    q = qrows[i]
                    topn = order_of(kg, q["ids"], q["sys"])[:20]
                    tops[("system", i)] = q["ids"][topn]
                    out.append(dict(arm="system", seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                    draw=q["draw"], recall=float(q["y"][topn].sum()) / q["den"]))
            print(f"combiners seed {s} done ({time.time() - t0:.0f}s)", flush=True)
        cb = pd.DataFrame(out)
        cb.to_csv(OUT / "combiner_rows.csv", index=False)
        kk = ["arm", "seed", "condition", "path", "draw"]
        chk = cb[cb.arm.isin(["comb_sys", "A", "system"])].merge(pd.read_csv(NAMES_DEDUP), on=kk, suffixes=("", "_n"))
        res["checks"]["controls_equal_corrected_names_test"] = f"{int(np.isclose(chk.recall, chk.recall_n).sum())} of {len(chk)}"
        res["combiner"] = {}
        for cond, gq in cb.groupby("condition"):
            per = gq.groupby(["arm", "path", "group"], as_index=False).recall.mean()
            w = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
            blk = {a: round(100 * float(w[a].mean()), 2) for a in ["system", *arms]}
            for a in arms:
                if a != "comb_sys":
                    blk[f"{a} - system"] = interval(w[a] - w["system"], w.group)
                if a.startswith("sys+sim+"):
                    blk[f"{a} - A"] = interval(w[a] - w["A"], w.group)
            res["combiner"][cond] = blk
        res["verdicts"] = {}
        for a in arms:
            if a in ("comb_sys",):
                continue
            h, c = res["combiner"]["hard"][f"{a} - system"], res["combiner"]["clean"][f"{a} - system"]
            res["verdicts"][a] = {"hard": "adopt" if h["estimate"] >= 1.0 and h["ci95"][0] > 0 else
                                  "positive, below threshold" if h["ci95"][0] > 0 else "a loss" if h["ci95"][1] < 0 else "no gain shown",
                                  "clean_loss_flag": bool(c["ci95"][1] < 0)}

        # realism: gains by how well studied the hidden member is (interaction partners in the team's graph)
        deg = np.diff(kg.P.tocsr().indptr)
        hard_keys = [k for k in members if k[0] == "hard"]
        occ = np.concatenate([deg[members[k]] for k in hard_keys])
        cuts = np.quantile(occ, [1 / 3, 2 / 3])
        third = lambda d: np.searchsorted(cuts, d, side="right")  # noqa: E731  0: least studied
        gaining = [a for a in arms if a != "comb_sys" and res["combiner"]["hard"][f"{a} - system"]["ci95"][0] > 0]
        res["realism"] = {"interaction_count_cut_points": cuts.tolist(),
                          "occurrences_per_third": np.bincount(third(occ), minlength=3).tolist(), "arms": {}}
        rr = []
        for i, q in enumerate(qrows):
            if q["condition"] != "hard":
                continue
            mem = members[(q["condition"], q["path"], q["draw"])]
            t = third(deg[mem])
            sys_hit = np.isin(mem, tops[("system", i)])
            for a in gaining:
                hit = np.isin(mem, tops[(a, i)])
                for th in range(3):
                    sel = t == th
                    rr.append(dict(arm=a, seed=q["seed"], path=q["path"], group=q["group"], draw=q["draw"], third=th,
                                   n=int(sel.sum()), arm_hits=int(hit[sel].sum()), sys_hits=int(sys_hit[sel].sum())))
        rdf = pd.DataFrame(rr)
        rdf.to_csv(OUT / "realism_rows.csv", index=False)
        for a in gaining:
            blk = {}
            for th, x in rdf[rdf.arm == a].groupby("third"):
                d = ratio_boot(x.group, [(x.arm_hits, x.n), (x.sys_hits, x.n)])
                blk[["least studied", "middle", "most studied"][th]] = {"members": int(x.n.sum()), "arm_rate": d["rates"][0],
                                                                         "system_rate": d["rates"][1], "gain": d["difference"]}
            blk["holds_in_least_studied_third"] = bool(blk["least studied"]["gain"]["ci95"][0] > 0)
            res["realism"]["arms"][a] = blk
        res["phase3c_note"] = [f"{s}: candidate stage-2 input for Phase 3c (not added)" for s in passing]
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ("passing", "verdicts")}, indent=1))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
