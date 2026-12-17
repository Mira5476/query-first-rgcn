"""Step A (NEXT_PLAN.md): round-1 precision@5 on the inner slices, and the three-seed average.

    python3 step_a.py
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import qf as Q

SEEDS = (11, 17, 31)
OUT = Q.OUT / "step_a"


@torch.no_grad()
def raw_scores(model, rows, chunk=64):
    out = []
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        s = model(Q.collate(part)).numpy()
        start = 0
        for r in part:
            out.append(s[start:start + len(r["pool"])])
            start += len(r["pool"])
    return out


def load_model(kg, k, seed):
    m = json.loads((Q.OUT / "runs" / f"qf_fold{k}_seed{seed}.json").read_text())
    ck = Q.OUT / "runs" / f"qf_fold{k}_seed{seed}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
    model = Q.make_model("qf", kg, seed)
    model.load_state_dict(torch.load(ck), strict=False)
    return model.eval()


def top_by_key(kg, r, s, k):
    vis = np.flatnonzero(r["visible"])
    order = np.lexsort((kg.tie[r["pool"][vis]], -np.asarray(s, dtype=np.float64)[vis]))
    return vis[order[:k]]


def main():
    torch.set_num_threads(2)
    kg = Q.D.load()
    prec, ens = [], []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        test_scores = {}
        for seed in SEEDS:
            model = load_model(kg, k, seed)
            for r, s in zip(rows["slice"], raw_scores(model, rows["slice"])):
                top5 = top_by_key(kg, r, s, 5)
                prec.append(dict(fold=k, seed=seed, path=r["path"], draw=r["draw"],
                                 precision5=float(r["target"][top5].sum()) / 5.0))
            for name in ("test_hard", "test_clean"):
                test_scores[(name, seed)] = raw_scores(model, rows[name])
        for name in ("test_hard", "test_clean"):
            for j, r in enumerate(rows[name]):
                vis = np.flatnonzero(r["visible"])
                ranks = np.zeros((len(SEEDS), len(r["pool"])))
                for i, seed in enumerate(SEEDS):
                    ranks[i, vis] = rankdata(-test_scores[(name, seed)][j][vis], method="average")
                hits, rec = Q.team_recall(kg, r, -ranks.mean(0))
                ens.append(dict(arm="qf_3seed_rank", seed=0, fold=k, condition=r["condition"], path=r["path"],
                                group=r["group"], draw=r["draw"], hits=hits, recall=rec))
        del rows
        print(f"fold {k} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.DataFrame(prec)
    p.to_csv(OUT / "slice_precision5.csv", index=False)
    per_run = p.groupby(["seed", "fold", "path"]).precision5.mean().groupby(["seed", "fold"]).mean()
    summary = {"precision5_mean_over_15_runs": float(per_run.mean()), "per_run_min_max": [float(per_run.min()), float(per_run.max())],
               "per_seed": p.groupby(["seed", "fold", "path"]).precision5.mean().groupby("seed").mean().round(4).to_dict(),
               "rule": "step C only if >= 0.60"}
    summary["step_c_go"] = bool(summary["precision5_mean_over_15_runs"] >= 0.60)
    e = pd.DataFrame(ens)
    e.to_csv(OUT / "rows_qf_3seed_rank.csv", index=False)
    summary["ensemble_recall"] = e.groupby(["condition", "path"]).recall.mean().groupby("condition").mean().round(4).to_dict()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
