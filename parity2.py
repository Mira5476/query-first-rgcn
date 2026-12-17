"""PARITY_PLAN.md part 2: system + qf_sum_40 through the team's combiner (cross-fitted, 2 threads). No network training."""
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)
import hashlib, json, sys
import numpy as np, pandas as pd, torch
import qf as Q, qf2, qf3
from amend3 import order_of
from overlap import P29, SEEDS, interval
from overlap2 import KIND
from step_a import raw_scores
from pathway_completion import fusion  # noqa: E402
import combiner_guard as CG  # every fit checks one entry per (query, seed) (AUDIT_DUPLICATES.md)

OUT = Q.OUT.parent / "overlap"


def load40(k, s):
    m = json.loads((qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.json").read_text())
    ck = qf3.OUT / f"qf_sum_40_fold{k}_seed{s}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
    net = qf2.make_model("qf_sum", s); net.load_state_dict(torch.load(ck)); return net.eval()


def main():
    torch.set_num_threads(2)
    kg = Q.D.load(); z = np.load(P29); qrows = []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k); nets = {s: load40(k, s) for s in SEEDS}
        for name, kind in KIND.items():
            sc = {s: raw_scores(nets[s], rows[name]) for s in SEEDS}
            for i, r in enumerate(rows[name]):
                vis = r["visible"]
                for s in SEEDS:
                    qrows.append(dict(condition=kind, fold=k, path=r["path"], group=r["group"], draw=r["draw"], seed=s, den=r["den"],
                                      ids=r["pool"][vis], y=r["target"][vis], sys=z[f"{k}|{s}|{kind}|{r['path']}|{r['draw']}"], qf=sc[s][i][vis]))
        del rows
        print(f"fold {k} scored", flush=True)
    arms = {"comb_sys": ("sys",), "comb_sys_qf40": ("sys", "qf")}
    feats = {(a, i): fusion.features({x: q[x] for x in src}, src, kg.tie[q["ids"]]) for i, q in enumerate(qrows) for a, src in arms.items()}
    out = []
    for s in SEEDS:
        for k in range(Q.C.FOLDS):
            tr = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] != k and q["condition"] == "hard"]
            te = [i for i, q in enumerate(qrows) if q["seed"] == s and q["fold"] == k]
            for arm in arms:
                comb = CG.fit([(feats[(arm, i)], qrows[i]["y"]) for i in tr], [CG.qkey(qrows[i]) for i in tr], s)
                for i in te:
                    q = qrows[i]; top = order_of(kg, q["ids"], comb(feats[(arm, i)]))[:20]
                    out.append(dict(arm=arm, seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"], draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
            for i in te:
                q = qrows[i]; top = order_of(kg, q["ids"], q["sys"])[:20]
                out.append(dict(arm="system", seed=s, fold=k, condition=q["condition"], path=q["path"], group=q["group"], draw=q["draw"], recall=float(q["y"][top].sum()) / q["den"]))
        print(f"combiners seed {s} done", flush=True)
    cb = pd.DataFrame(out); cb.to_csv(OUT / "rows_parity2.csv", index=False)
    prev = pd.read_csv(OUT / "rows_combiner_posthoc.csv")
    key = ["arm", "seed", "condition", "path", "draw"]
    mm = cb[cb.arm.isin(["comb_sys", "system"])].merge(prev, on=key, suffixes=("", "_prev"))
    check = {"rows_compared": int(len(mm)), "rows_differing": int((~np.isclose(mm.recall, mm.recall_prev)).sum())}
    check["passed"] = bool(check["rows_compared"] == 2 * 3 * 2 * 2984 and check["rows_differing"] == 0)
    print("check:", check)
    res = {"check": check, "by_condition": {}}
    for cond, g in cb.groupby("condition"):
        per = g.groupby(["arm", "path", "group"], as_index=False).recall.mean()
        w = per.pivot_table(index=["path", "group"], columns="arm", values="recall").reset_index()
        blk = {a: round(100 * float(w[a].mean()), 2) for a in ("system", *arms)}
        blk["per_seed"] = {a: g[g.arm == a].groupby(["seed", "path"]).recall.mean().groupby("seed").mean().mul(100).round(2).to_dict() for a in ("system", *arms)}
        for a, b in (("comb_sys_qf40", "system"), ("comb_sys_qf40", "comb_sys"), ("comb_sys", "system")):
            blk[f"{a} - {b}"] = interval(w[a] - w[b], w.group)
        res["by_condition"][cond] = blk
    (OUT / "results_parity2.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
