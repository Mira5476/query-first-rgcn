"""Corrected rerun of the names test on the 256 lists (NAMES256_RESULTS.md, correction of 6 December 2026).

The recorded run fitted every combiner on each held-out query four times (AUDIT_DUPLICATES.md). This reruns the
combiner stage of names256.py unchanged, on the cached per-query inputs reduced to one copy of each query, through
the shared guard. Outputs go beside the originals: out/names256/rows_dedup.csv, results_dedup.json.

    python3 names256_dedup.py
"""
import json, pickle

import numpy as np
import pandas as pd
import torch

import qf as Q
from amend3 import order_of
from overlap import SEEDS, interval
import combiner_guard as CG
from combiner_guard import fusion

OUT = Q.OUT.parent / "names256"


def main():
    torch.set_num_threads(2)
    kg = Q.D.load()
    with open(OUT / "qrows.pkl", "rb") as f:
        raw, label_mismatch = pickle.load(f)
    first, same = {}, 0
    for r in raw:
        key = CG.qkey(r)
        if key in first:
            a = first[key]
            same += all(np.array_equal(a[x], r[x]) for x in ("ids", "y", "sys", "sim", "prefix", "qf40")) and a["den"] == r["den"]
        else:
            first[key] = r
    qrows = list(first.values())
    assert same == len(raw) - len(qrows) and len(qrows) == 2984 * 2 * 3 and label_mismatch == 0
    CG.assert_unique([CG.qkey(q) for q in qrows], "query-table entries")
    del raw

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
    cb.to_csv(OUT / "rows_dedup.csv", index=False)

    res = {"duplicates_removed": len(first) and int(same), "queries_kept": len(qrows), "by_condition": {}}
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
    # check: the system rows equal the recorded run's, and comb_sys / A equal the systematic screen's deduplicated controls
    key = ["arm", "seed", "condition", "path", "draw"]
    rec = pd.read_csv(OUT / "rows.csv").drop_duplicates(key)
    sysm = cb[cb.arm == "system"].merge(rec, on=key, suffixes=("", "_rec"))
    syst = pd.read_csv(Q.OUT.parent / "systematic" / "combiner_rows.csv")
    ctl = cb[cb.arm.isin(["comb_sys", "A"])].merge(syst, on=key, suffixes=("", "_sys"))
    res["checks"] = {"system_rows_equal_recorded": f"{int(np.isclose(sysm.recall, sysm.recall_rec).sum())} of {len(sysm)}",
                     "controls_equal_systematic_screen": f"{int(np.isclose(ctl.recall, ctl.recall_sys).sum())} of {len(ctl)}"}
    (OUT / "results_dedup.json").write_text(json.dumps(res, indent=1))
    for cond, blk in res["by_condition"].items():
        print("==", cond, {a: blk[a] for a in ("system", *arms)})
        for k_, v in blk.items():
            if " - " in k_:
                print(f"   {k_:16s} {v['estimate']:+6.2f} 95% [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] 98% [{v['ci98_nominal'][0]:+.2f}, {v['ci98_nominal'][1]:+.2f}]")
    print("verdict:", res["verdict"], "| checks:", res["checks"])


if __name__ == "__main__":
    main()
