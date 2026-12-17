"""SYSTEMATIC_PLAN.md: complex completion and mined rules, screened against the team's P31 system B (256 lists).

    python3 systematic.py            everything (checks, scores, screen, combiner arms for passing scores)
"""
from __future__ import annotations
from settings import DATA, HPO_OBO  # noqa: E402,F401  (paths; puts the team package on sys.path)

import json, math, pickle, sys, time
from collections import Counter

import numpy as np
import pandas as pd
import torch

import qf as Q
from amend3 import order_of, ratio_boot
from overlap import SEEDS, interval

from pathway_completion import fusion  # noqa: E402
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "systematic"
KGROWS = str(DATA / "kg_cellcomp_hpo_rows.csv")
HPO = str(HPO_OBO)
QROWS = Q.OUT.parent / "names256" / "qrows.pkl"
NAMES_ROWS = Q.OUT.parent / "names256" / "rows.csv"
W256 = Q.OUT.parent / "phase1"
ROOT_GO = "32991"  # protein-containing complex (kg.csv drops the GO: prefix and leading zeros)
FEATS, THRESH = ("interact", "function", "two_step", "pathway"), (1, 2, 3)
RULES = [((f, t),) for f in FEATS for t in THRESH] + [((f1, t1), (f2, t2)) for i, f1 in enumerate(FEATS)
                                                         for f2 in FEATS[i + 1:] for t1 in THRESH for t2 in THRESH]
SCORES = ("complex", "complex_noguard", "mined_rules")
GATED = ("complex", "mined_rules")


def rule_text(rule):
    words = {"interact": "interacts with ≥{} inputs", "function": "shares a molecular function with ≥{} inputs",
             "two_step": "reaches ≥{} inputs through one intermediate protein",
             "pathway": "shares a training pathway with ≥{} inputs"}
    return " AND ".join(words[f].format(t) for f, t in rule)


# ------------------------------------------------------------ complexes
def build_complexes(kg):
    d = pd.read_csv(KGROWS, dtype={"x_id": str, "y_id": str}, low_memory=False)
    # direction convention, checked on HPO: the first copy of each pair is parent -> child
    par = {}
    cur = None
    for line in open(HPO):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: HP:"):
            cur = int(line[7:])
        elif line.startswith("is_a: HP:") and cur is not None:
            par.setdefault(cur, set()).add(int(line[9:16]))

    def first_copies(rel):
        e = d[d.relation == rel].sort_values("row")
        key = np.minimum(e.x_index, e.y_index).astype(str) + "-" + np.maximum(e.x_index, e.y_index).astype(str)
        assert (key.value_counts() == 2).all()
        return e[~key.duplicated()]

    hp = first_copies("phenotype_phenotype")
    hpo_check = {"pairs": int(len(hp)),
                 "first_copy_x_is_parent": int(sum(int(r.x_id) in par.get(int(r.y_id), ()) for r in hp.itertuples())),
                 "first_copy_y_is_parent": int(sum(int(r.y_id) in par.get(int(r.x_id), ()) for r in hp.itertuples()))}
    cc = first_copies("cellcomp_cellcomp")
    ids = dict(zip(pd.concat([cc.x_index, cc.y_index]), pd.concat([cc.x_id, cc.y_id])))
    names = dict(zip(pd.concat([cc.x_index, cc.y_index]), pd.concat([cc.x_name, cc.y_name])))
    root = [i for i, g in ids.items() if g == ROOT_GO]
    assert len(root) == 1 and names[root[0]] == "protein-containing complex"
    kids = {}
    for a, b in zip(cc.x_index, cc.y_index):
        kids.setdefault(a, []).append(b)
    desc, stack = set(), list(root)
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in desc:
                desc.add(c)
                stack.append(c)
    cp = d[(d.relation == "cellcomp_protein") & (d.x_type == "cellular_component")]
    pos = {int(c): i for i, c in enumerate(kg.cand)}
    out = []
    for t, g in cp[cp.x_index.isin(desc)].groupby("x_index"):
        mem = sorted({pos[int(p)] for p in g.y_index if int(p) in pos})
        if 2 <= len(mem) <= 100:
            out.append({"node": int(t), "go": f"GO:{int(ids.get(t, g.x_id.iloc[0])):07d}", "name": names.get(t, g.x_name.iloc[0]),
                        "members": mem})
    info = {"hpo_direction_check": hpo_check, "descendants_of_GO:0032991": len(desc), "complexes_2_100": len(out),
            "median_size": float(np.median([len(c["members"]) for c in out])),
            "proteins_in_a_complex": len({p for c in out for p in c["members"]})}
    return out, info


def complex_scores(comp, in_c, inputs, ids, truth):
    """Both versions for one query; ids are list positions of the candidates."""
    cnt = Counter(j for p in inputs for j in in_c.get(int(p), ()))
    good = {j: n for j, n in cnt.items() if n >= 2}
    tset = set(int(t) for t in truth)
    near = {j for j in good if len(set(comp[j]["members"]) & tset) / len(set(comp[j]["members"]) | tset) >= 0.5}
    out = {}
    for name, use in (("complex", {j: n for j, n in good.items() if j not in near}), ("complex_noguard", good)):
        val = {j: n / math.sqrt(len(comp[j]["members"])) for j, n in use.items()}
        out[name] = np.array([max((val[j] for j in in_c.get(int(c), ()) if j in val), default=0.0) for c in ids])
    return out, {"complexes_with_2_inputs": len(good), "removed_by_guard": len(near)}


# ------------------------------------------------------------ mined rules
class Graph:
    def __init__(self, kg):
        self.P = (kg.P > 0).astype(np.float64).tocsr()
        self.G = (kg.G > 0).astype(np.float64).tocsr()

    def features(self, m, inputs, ids):
        inputs, ids = np.asarray(inputs), np.asarray(ids)
        interact = np.asarray(self.P[ids][:, inputs].sum(1)).ravel()
        function = np.asarray(((self.G[ids] @ self.G[inputs].T) > 0).sum(1)).ravel()
        two_step = np.asarray(((self.P[ids] @ self.P[:, inputs]) > 0).sum(1)).ravel()
        per_path = np.asarray(m[:, inputs].sum(1)).ravel()
        mc = m[:, ids].tocsc().astype(np.float64)
        pathway = np.asarray(mc.multiply(per_path[:, None]).max(0).todense()).ravel()
        return np.column_stack([interact, function, two_step, pathway]).astype(np.int16)


def fires(F):
    col = {f: i for i, f in enumerate(FEATS)}
    return np.column_stack([np.logical_and.reduce([F[:, col[f]] >= t for f, t in rule]) for rule in RULES])


def learn_rules(kg, g, k):
    with open(W256 / f"rows_w256_fold{k}.pkl", "rb") as f:
        rows = pickle.load(f)
    Fs, ys = [], []
    for part in ("train", "slice"):
        mcache = {}
        for r in rows[part]:
            u = int(r["u"])
            if u not in mcache:
                mcache = {u: kg.masked_membership(u, (k,))}
            inputs = r["proteins"][:Q.C.N_CLUES].astype(np.int64)
            Fs.append(g.features(mcache[u], inputs, r["pool"].astype(np.int64)))
            ys.append(r["target"])
    del rows
    F, y = np.vstack(Fs), np.concatenate(ys)
    X = fires(F)
    base = float(y.mean())
    firings = X.sum(0)
    hits = (X & y[:, None]).sum(0)
    prec = np.where(firings > 0, hits / np.maximum(firings, 1), 0.0)
    tab = pd.DataFrame({"rule": [rule_text(r) for r in RULES], "firings": firings, "members": hits, "precision": prec,
                        "lift": prec / base})
    tab["kept"] = (tab.firings >= 50) & (tab.precision >= 2 * base)
    return tab, base, len(y)


def rule_score(F, prec_kept, kept_idx, tie_ids_tie):
    """AnyBURL-style maximum aggregation as one scalar that reproduces the lexicographic order exactly."""
    X = fires(F)[:, kept_idx]
    V = np.sort(np.where(X, prec_kept[None, :], 0.0), axis=1)[:, ::-1]
    top = V[:, 0] if V.shape[1] else np.zeros(len(F))
    order = np.lexsort((tie_ids_tie,) + tuple(-V[:, j] for j in range(V.shape[1] - 1, -1, -1)))
    s = top.copy()
    fired = top > 0
    if fired.any():
        u = np.unique(top[fired])
        gap = np.min(np.diff(u)) if len(u) > 1 else 1.0
        delta = 0.5 * gap
        pos = np.empty(len(order), int)
        pos[order] = np.arange(len(order))
        for v in u:
            cls = np.flatnonzero(top == v)
            rk = np.argsort(pos[cls])
            r_ = np.empty(len(cls))
            r_[rk] = np.arange(len(cls))
            s[cls] = v + delta * (1 - r_ / len(cls))
    return s, fired


# ------------------------------------------------------------ main
def main():
    torch.set_num_threads(2)
    t0 = time.time()
    kg = Q.D.load()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"plan": "SYSTEMATIC_PLAN.md", "checks": {}}
    with open(QROWS, "rb") as f:
        raw, _ = pickle.load(f)
    # Amendment 1: the names-test cache holds every query 4 times (identical copies); keep the first copy of each
    first, dup_same = {}, 0
    for r in raw:
        key = (r["condition"], r["seed"], r["path"], r["draw"])
        if key in first:
            a = first[key]
            dup_same += all(np.array_equal(a[f], r[f]) for f in ("ids", "y", "sys", "sim")) and a["den"] == r["den"]
        else:
            first[key] = r
    qrows = list(first.values())
    res["checks"]["names_cache_deduplicated"] = {"rows_in_cache": len(raw), "kept": len(qrows), "identical_copies": int(dup_same)}
    assert dup_same == len(raw) - len(qrows)
    del raw
    u_of = {int(kg.ids[u]): int(u) for u in kg.train}

    # check: the system reproduces P31's recorded levels
    g = pd.DataFrame([dict(seed=q["seed"], condition=q["condition"], path=q["path"],
                           recall=float(q["y"][order_of(kg, q["ids"], q["sys"])[:20]].sum()) / q["den"]) for q in qrows])
    lv = {c: round(float(100 * x.groupby("path").recall.mean().mean()), 2) for c, x in g.groupby("condition")}
    res["checks"]["system_levels"] = lv
    assert lv == {"clean": 49.75, "hard": 46.14} and len(qrows) == 2984 * 2 * 3, lv

    # check: P31's lists equal the team's wide_pool lists (Phase 1 rows) for every held-out query
    same, total = 0, 0
    for k in range(5):
        with open(W256 / f"rows_w256_fold{k}.pkl", "rb") as f:
            rows = pickle.load(f)
        w = {(r["condition"], int(r["path"]), int(r["draw"])): np.sort(r["pool"]) for p in ("test_hard", "test_clean") for r in rows[p]}
        for q in qrows:
            if q["fold"] == k and q["seed"] == SEEDS[0]:
                total += 1
                same += bool(np.array_equal(np.sort(q["ids"]), w[(q["condition"], q["path"], q["draw"])]))
        del rows
    res["checks"]["p31_lists_equal_wide_pool"] = {"queries": total, "identical": same}
    assert same == total == 2984 * 2
    print("checks passed", res["checks"], f"({time.time() - t0:.0f}s)", flush=True)

    # complexes
    comp, cinfo = build_complexes(kg)
    res["complexes"] = cinfo
    (OUT / "complexes.json").write_text(json.dumps(comp))
    in_c = {}
    for j, c in enumerate(comp):
        for p in c["members"]:
            in_c.setdefault(p, []).append(j)
    print("complexes", cinfo, flush=True)

    # mined rules: learned per held-out fold on the other folds' training queries
    gr = Graph(kg)
    learned = {}
    for k in range(5):
        tab, base, n = learn_rules(kg, gr, k)
        tab.to_csv(OUT / f"rules_fold{k}.csv", index=False)
        learned[k] = (tab, base)
        res.setdefault("rules", {})[k] = {"training_pairs": n, "base_rate": base, "kept": int(tab.kept.sum())}
        print(f"rules fold {k}: {n} training pairs, base rate {base:.4f}, {int(tab.kept.sum())} of {len(tab)} kept "
              f"({time.time() - t0:.0f}s)", flush=True)
    allk = pd.concat([learned[k][0].assign(fold=k) for k in range(5)])
    kept_all = allk.groupby("rule").kept.all()
    top = (allk[allk.rule.isin(kept_all[kept_all].index)].groupby("rule")
           .agg(precision=("precision", "mean"), precision_min=("precision", "min"), precision_max=("precision", "max"),
                firings=("firings", "mean"), lift=("lift", "mean")).sort_values("precision", ascending=False).head(30))
    top.to_csv(OUT / "top30_rules.csv")

    # check: vectorised features equal direct graph lookups on sampled candidates
    rng = np.random.default_rng(5)
    q0 = [q for q in qrows if q["seed"] == SEEDS[0]]
    ok = []
    for q in [q0[i] for i in rng.choice(len(q0), 6, replace=False)]:
        u = u_of[q["path"]]
        qq = Q.D.make_query(kg, u, q["draw"], q["condition"])
        m = kg.masked_membership(u, (q["fold"],))
        F = gr.features(m, qq.clues, q["ids"])
        for i in rng.choice(len(q["ids"]), 5, replace=False):
            c = int(q["ids"][i])
            nb = set(gr.P[c].indices)
            direct = [sum(int(x) in nb for x in qq.clues),
                      sum(bool(set(gr.G[c].indices) & set(gr.G[int(x)].indices)) for x in qq.clues),
                      sum(bool(nb & set(gr.P[int(x)].indices)) for x in qq.clues),
                      max([len(set(m[p].indices) & set(int(x) for x in qq.clues)) for p in np.flatnonzero(m[:, c].toarray().ravel())], default=0)]
            ok.append(list(F[i]) == direct)
    res["checks"]["rule_features_equal_direct_lookups"] = f"{sum(ok)} of {len(ok)}"
    assert all(ok)

    # new scores on the held-out queries (seed-independent)
    scores, guard_rows = {}, []
    for q in q0:
        u = u_of[q["path"]]
        qq = Q.D.make_query(kg, u, q["draw"], q["condition"])
        key = (q["condition"], q["path"], q["draw"])
        cs, gi = complex_scores(comp, in_c, qq.clues, q["ids"], qq.truth)
        guard_rows.append(dict(condition=q["condition"], fold=q["fold"], path=q["path"], draw=q["draw"], **gi))
        tab, _ = learned[q["fold"]]
        kept_idx = np.flatnonzero(tab.kept.values)
        F = gr.features(kg.masked_membership(u, (q["fold"],)), qq.clues, q["ids"])
        rs, _ = rule_score(F, tab.precision.values[kept_idx], kept_idx, kg.tie[q["ids"]])
        scores[key] = {"complex": cs["complex"], "complex_noguard": cs["complex_noguard"], "mined_rules": rs}
    gdf = pd.DataFrame(guard_rows)
    gdf.to_csv(OUT / "complex_guard_rows.csv", index=False)
    res["complex_guard"] = {c: {"queries_with_a_complex_holding_2_inputs": int((x.complexes_with_2_inputs > 0).sum()),
                                "queries": int(len(x)), "queries_with_a_complex_removed": int((x.removed_by_guard > 0).sum()),
                                "complexes_removed": int(x.removed_by_guard.sum())} for c, x in gdf.groupby("condition")}
    with open(OUT / "scores.pkl", "wb") as f:
        pickle.dump(scores, f)
    print(f"scores built ({time.time() - t0:.0f}s)", flush=True)

    # screen
    recs = []
    for q in qrows:
        key = (q["condition"], q["path"], q["draw"])
        y, ids = q["y"], q["ids"]
        so = order_of(kg, ids, q["sys"])
        sys_top = set(so[:20].tolist())
        outside = np.setdiff1d(np.arange(len(ids)), so[:20])
        for si, sname in enumerate(SCORES):
            s = scores[key][sname]
            topn = order_of(kg, ids, s)[:20]
            for version, picks in (("firing", [t for t in topn if s[t] > 0 and t not in sys_top]),
                                   ("literal", [t for t in topn if t not in sys_top])):
                kk = len(picks)
                nxt = so[20:20 + kk]
                rnd = np.random.default_rng([781 if version == "firing" else 782, q["path"], q["draw"], q["seed"], si]).choice(
                    outside, min(kk, len(outside)), replace=False)
                recs.append(dict(score=sname, version=version, condition=q["condition"], fold=q["fold"], path=q["path"],
                                 group=q["group"], draw=q["draw"], seed=q["seed"], k=kk,
                                 a_m=int(y[picks].sum()) if kk else 0, b_m=int(y[nxt].sum()), b_p=len(nxt),
                                 c_m=int(y[rnd].sum()), c_p=len(rnd)))
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "screen_rows.csv", index=False)
    res["screen"] = {}
    for (sname, version, cond), x in df.groupby(["score", "version", "condition"]):
        fire = x[x.k > 0]
        ab = ratio_boot(fire.group, [(fire.a_m, fire.k), (fire.b_m, fire.b_p)])
        ac = ratio_boot(fire.group, [(fire.a_m, fire.k), (fire.c_m, fire.c_p)])
        blk = {"query_seeds": int(len(x)), "with_k0": int((x.k == 0).sum()),
               "queries_with_k0_every_seed": int((x.groupby(["path", "draw"]).k.max() == 0).sum()),
               "firing_rate": float((x.k > 0).mean()), "mean_k": float(x.k.mean()), "mean_k_when_firing": float(fire.k.mean()),
               "a_new_picks": ab["rates"][0], "b_system_next": ab["rates"][1], "c_random": ac["rates"][1],
               "a_minus_b": ab["difference"], "a_minus_c": ac["difference"]}
        blk["passes"] = bool(ab["difference"]["ci95"][0] > 0)
        res["screen"][f"{sname}|{version}|{cond}"] = blk
    passing = [s for s in GATED if res["screen"][f"{s}|firing|hard"]["passes"]]
    res["passing"] = passing
    print("screen done; passing (firing picks, hard):", passing, flush=True)

    # combiner arms for passing scores (the team's P25 recipe, cross-fitted as in the names test)
    if True:  # Amendment 1: the controls run whether or not a score passes
        for q in qrows:
            key = (q["condition"], q["path"], q["draw"])
            for sname in passing:
                q[sname] = scores[key][sname]
                q[sname + "_fired"] = (scores[key][sname] > 0).astype(np.float64)
        arms = {"comb_sys": ("sys",), "A": ("sys", "sim")}
        for sname in passing:
            arms[f"sys+{sname}"] = ("sys", sname, sname + "_fired")
            arms[f"sys+sim+{sname}"] = ("sys", "sim", sname, sname + "_fired")
        feats = {(a, i): fusion.features({x: q[x] for x in src}, src, kg.tie[q["ids"]]) for i, q in enumerate(qrows)
                 for a, src in arms.items()}
        out = []
        for s in SEEDS:
            for k in range(5):
                tr = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
                te = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
                for arm in arms:
                    comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in tr], [CG.qkey(qrows[i]) for i in tr], s)
                    for i in te:
                        q = qrows[i]
                        topn = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                        out.append(dict(arm=arm, seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                        draw=q["draw"], recall=float(q["y"][topn].sum()) / q["den"]))
                for i in te:
                    q = qrows[i]
                    topn = order_of(kg, q["ids"], q["sys"])[:20]
                    out.append(dict(arm="system", seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"],
                                    draw=q["draw"], recall=float(q["y"][topn].sum()) / q["den"]))
            print(f"combiners seed {s} done ({time.time() - t0:.0f}s)", flush=True)
        cb = pd.DataFrame(out)
        cb.to_csv(OUT / "combiner_rows.csv", index=False)
        nm = pd.read_csv(NAMES_ROWS)
        kk = ["arm", "seed", "condition", "path", "draw"]
        nm = nm.drop_duplicates(kk)
        chk = cb[cb.arm.isin(["comb_sys", "A", "system"])].merge(nm, on=kk, suffixes=("", "_names"))
        res["checks"]["controls_against_names_test"] = {
            "rows": int(len(chk)), "identical": {a: int(np.isclose(x.recall, x.recall_names).sum()) for a, x in chk.groupby("arm")},
            "names_test_recorded": json.loads((NAMES_ROWS.parent / "results.json").read_text())["by_condition"]["hard"]["A - system"]}
        res["combiner"] = {}
        for cond, gq in cb.groupby("condition"):
            per = gq.groupby(["arm", "path", "group"], as_index=False).recall.mean()
            w = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
            blk = {a: round(100 * float(w[a].mean()), 2) for a in ["system", *arms]}
            for a in arms:
                if a != "comb_sys":
                    blk[f"{a} - system"] = interval(w[a] - w["system"], w.group)
            for sname in passing:
                blk[f"sys+sim+{sname} - A"] = interval(w[f"sys+sim+{sname}"] - w["A"], w.group)
            res["combiner"][cond] = blk
        res["verdicts"] = {}
        for a in arms:
            if a == "comb_sys":
                continue
            h, c = res["combiner"]["hard"][f"{a} - system"], res["combiner"]["clean"][f"{a} - system"]
            lo, hi, est = h["ci95"][0], h["ci95"][1], h["estimate"]
            res["verdicts"][a] = {"hard": "adopt" if est >= 1.0 and lo > 0 else "positive, below threshold" if lo > 0
                                  else "a loss" if hi < 0 else "no gain shown", "clean_loss_flag": bool(c["ci95"][1] < 0)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k in ("passing", "verdicts")}, indent=1))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
