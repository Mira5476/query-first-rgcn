"""Phase 0 (PHASE0_PLAN.md): learning curve and miss breakdown, on the inner slices only.

    python3 phase0.py curve FOLD FRACTION DRAW      one learning-curve run (FRACTION in 25 50 75 100)
    python3 phase0.py report_curve
    python3 phase0.py misses
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import qf as Q
import qf2
import qf3
from overlap import interval

OUT = Q.OUT.parent / "phase0"
SEEDS = (11, 17, 31)
EPOCHS = 40
FRACTIONS = (25, 50, 75, 100)
BANDS = ((5, 10), (11, 20), (21, 40), (41, 95))


def halves(kg, k):
    """Split fold k's inner slice by overlap group into halves A and B (fixed)."""
    _, sl, _ = Q.fold_parts(kg, k)
    groups = {}
    for u in sl:
        groups.setdefault(int(kg.groups[u]), []).append(u)
    keys = sorted(groups)
    order = [keys[i] for i in np.random.default_rng([5050, k]).permutation(len(keys))]
    order.sort(key=lambda g: -len(groups[g]))  # stable: ties keep the shuffled order
    a, b = [], []
    for g in order:
        (a if len(a) <= len(b) else b).extend(groups[g])
    return set(a), set(b)


def subset(kg, k, frac, d):
    """Nested training subset: shortest prefix of permuted overlap groups holding >= frac of the training pathways."""
    _, _, tr = Q.fold_parts(kg, k)
    groups = {}
    for u in tr:
        groups.setdefault(int(kg.groups[u]), []).append(u)
    keys = sorted(groups)
    order = [keys[i] for i in np.random.default_rng([6060, k, d]).permutation(len(keys))]
    chosen, n = [], 0
    for g in order:
        if n >= frac / 100 * len(tr):
            break
        chosen.extend(groups[g])
        n += len(groups[g])
    return set(chosen)


def mean_slice_recall(model, kg, rows):
    rec = [x[1] for x in Q.score_rows(model, kg, rows)]
    return float(pd.DataFrame({"u": [r["u"] for r in rows], "rec": rec}).groupby("u").rec.mean().mean())


def code_sha():
    return hashlib.sha256(b"".join(open(n, "rb").read() for n in ("phase0.py", "qf3.py", "qf2.py", "qf.py", "model.py"))).hexdigest()


def curve(k, frac, d):
    torch.set_num_threads(1)
    seed = SEEDS[d]
    kg = Q.D.load()
    rows = Q.load_rows(k)
    for name in ("test_hard", "test_clean"):
        rows.pop(name)  # held-out folds are not touched in Phase 0
    A, B = halves(kg, k)
    keep = subset(kg, k, frac, d)
    train = [r for r in rows["train"] if r["u"] in keep]
    rows_a = [r for r in rows["slice"] if r["u"] in A]
    rows_b = [r for r in rows["slice"] if r["u"] in B]
    by_draw = {dr: [r for r in train if r["draw"] == dr] for dr in Q.DRAWS}
    model = qf2.make_model("qf_sum", seed)
    opt = torch.optim.AdamW(model.parameters(), lr=Q.LR, weight_decay=Q.WD)
    rng = np.random.default_rng([seed, k, 5])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, EPOCHS + 1):
        data = by_draw[Q.DRAWS[(epoch - 1) % len(Q.DRAWS)]]
        order = rng.permutation(len(data))
        model.train()
        for i in range(0, len(order), Q.BATCH):
            part = [data[j] for j in order[i:i + Q.BATCH]]
            loss = Q.pairwise_loss(model(Q.collate(part)), None, part)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Q.CLIP)
            opt.step()
        model.eval()
        v = mean_slice_recall(model, kg, rows_a)
        checks.append({"epoch": epoch, "half_a_recall20": v, "elapsed_s": time.time() - t0})
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval()
    out = [dict(fold=k, frac=frac, draw_index=d, seed=seed, path=r["path"], u=r["u"], group=r["group"], qdraw=r["draw"],
                hits=h, recall=rec) for r, (h, rec) in zip(rows_b, Q.score_rows(model, kg, rows_b))]
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"curve_fold{k}_f{frac}_d{d}"
    pd.DataFrame(out).to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.json").write_text(json.dumps({
        "fold": k, "frac": frac, "draw_index": d, "seed": seed, "n_train_pathways": len(keep),
        "n_train_queries": len(train), "n_half_a": len(A), "n_half_b": len(B), "kept_epoch": best[1],
        "kept_half_a_recall20": best[0], "checks": checks, "wall_s": time.time() - t0, "code_sha256": code_sha()}))
    print(f"fold {k} frac {frac} draw {d}: n_train {len(keep)} kept epoch {best[1]} half B {np.mean([o['recall'] for o in out]):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)


def report_curve():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("curve_fold*_f*_d*.csv"))])
    man = [json.loads(p.read_text()) for p in sorted(OUT.glob("curve_fold*_f*_d*.json"))]
    shas = {m["code_sha256"] for m in man}
    assert len(man) == 60 and len(shas) == 1, (len(man), len(shas))
    n_train = pd.DataFrame(man).groupby("frac").n_train_pathways.mean()
    unit = df.groupby(["frac", "fold", "path", "group"], as_index=False).recall.mean()
    w = unit.pivot_table(index=["fold", "path", "group"], columns="frac", values="recall").reset_index()
    res = {"n_units": int(len(w)), "levels": {}, "per_fold": {}, "n_train_pathways_mean": n_train.round(1).to_dict()}
    for f in FRACTIONS:
        res["levels"][f] = interval(w[f], w.group)
        res["per_fold"][f] = w.groupby("fold")[f].mean().mul(100).round(2).to_dict()
    res["differences"] = {f"{a} - {b}": interval(w[a] - w[b], w.group) for a, b in ((100, 75), (75, 50), (50, 25), (100, 25))}
    x = np.log2([n_train[f] for f in FRACTIONS])
    yv = np.array([res["levels"][f]["estimate"] for f in FRACTIONS])
    res["slope_points_per_doubling"] = float(np.polyfit(x, yv, 1)[0])
    d = res["differences"]["100 - 75"]
    res["verdict"] = {"rule": "data-limited (Phase 2 first) if 100% - 75% >= +0.5 points with the 95% lower end above zero; otherwise Phase 3 first",
                      "data_limited": bool(d["estimate"] >= 0.5 and d["ci95"][0] > 0)}
    res["verdict"]["phase_first"] = 2 if res["verdict"]["data_limited"] else 3
    res["kept_epochs"] = pd.DataFrame(man).groupby("frac").kept_epoch.agg(["min", "median", "max"]).to_dict(orient="index")
    (OUT / "curve_results.json").write_text(json.dumps(res, indent=1, default=float))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=150)
    lo = [res["levels"][f]["ci95"][0] for f in FRACTIONS]
    hi = [res["levels"][f]["ci95"][1] for f in FRACTIONS]
    ax.fill_between(x, lo, hi, color="#9db7d5", alpha=0.5, linewidth=0)
    ax.plot(x, yv, "o-", color="#1f4e79")
    for xi, yi, f, n in zip(x, yv, FRACTIONS, [n_train[f] for f in FRACTIONS]):
        ax.annotate(f"{f}% ({n:.0f})", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_xlabel("log2(training pathways)")
    ax.set_ylabel("Recall@20, half B (%)")
    ax.set_title("qf_sum, 40 epochs: learning curve on inner slices", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png")
    print(json.dumps(res, indent=1, default=float))


def misses():
    torch.set_num_threads(2)
    kg = Q.D.load()
    recs = []
    for k in range(5):
        rows = Q.load_rows(k)["slice"]
        for s in SEEDS:
            m = json.loads((qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.json").read_text())
            ck = qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.pt"
            assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
            net = qf2.make_model("qf_sum", s)
            net.load_state_dict(torch.load(ck))
            net.eval()
            from step_a import raw_scores
            for r, sc in zip(rows, raw_scores(net, rows)):
                q = Q.D.make_query(kg, r["u"], r["draw"], "hard")
                hidden = np.setdiff1d(q.truth, q.excluded)
                vis = np.flatnonzero(r["visible"])
                ids = r["pool"][vis]
                order = ids[np.lexsort((kg.tie[ids], -np.asarray(sc, dtype=np.float64)[vis]))]
                rank = {int(p): i + 1 for i, p in enumerate(order)}
                c = {"not_on_list": 0, "recovered": 0, "ranks_21_40": 0, "ranks_41plus": 0}
                for h in hidden:
                    rr = rank.get(int(h))
                    c["not_on_list" if rr is None else "recovered" if rr <= 20 else "ranks_21_40" if rr <= 40 else "ranks_41plus"] += 1
                assert len(hidden) == r["den"]
                recs.append(dict(fold=k, seed=s, path=r["path"], draw=r["draw"], hidden=len(hidden), **c))
        print(f"fold {k} done", flush=True)
    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "misses_rows.csv", index=False)
    cls = ["recovered", "ranks_21_40", "ranks_41plus", "not_on_list"]
    res = {"all": {c: round(100 * float(df[c].sum() / df.hidden.sum()), 2) for c in cls}}
    res["all"]["hidden_occurrences"] = int(df.hidden.sum())
    for lo, hi in BANDS:
        g = df[(df.hidden >= lo) & (df.hidden <= hi)]
        res[f"band_{lo}_{hi}"] = {c: round(100 * float(g[c].sum() / g.hidden.sum()), 2) for c in cls}
        res[f"band_{lo}_{hi}"].update(queries=int(len(g) / len(SEEDS)), pathways=int(g.path.nunique()), hidden_occurrences=int(g.hidden.sum()))
    (OUT / "misses_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "curve":
        curve(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "report_curve":
        report_curve()
    else:
        misses()
