"""C0 (C_PLAN.md): qf_sum's round-1 precision by rank on the inner slices; picks k and the rank weights."""
import hashlib, json
import numpy as np, pandas as pd, torch
import qf as Q, qf2
from step_a import raw_scores, top_by_key
torch.set_num_threads(2)
kg = Q.D.load()
rows_out = []
for k in range(5):
    rows = Q.load_rows(k)
    for seed in (11, 17, 31):
        m = json.loads((qf2.OUT / f"qf_sum_fold{k}_seed{seed}.json").read_text())
        ck = qf2.OUT / f"qf_sum_fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        model = qf2.make_model("qf_sum", seed); model.load_state_dict(torch.load(ck)); model.eval()
        for r, s in zip(rows["slice"], raw_scores(model, rows["slice"])):
            top = top_by_key(kg, r, s, 5)
            rows_out.append(dict(fold=k, seed=seed, path=r["path"], draw=r["draw"], **{f"hit{j+1}": float(r["target"][top[j]]) for j in range(5)}))
    del rows
df = pd.DataFrame(rows_out)
per_run = df.groupby(["seed", "fold", "path"]).mean(numeric_only=True).groupby(["seed", "fold"]).mean()
rank_prec = per_run[[f"hit{j}" for j in range(1, 6)]].mean()
prec_at = {kk: float(rank_prec.iloc[:kk].mean()) for kk in range(1, 6)}
ok = [kk for kk, v in prec_at.items() if v >= 0.60]
k_pick = max(ok) if ok else 1
out = {"precision_at_rank": {j: round(float(v), 4) for j, v in enumerate(rank_prec, 1)},
       "precision_at_k": {kk: round(v, 4) for kk, v in prec_at.items()}, "k": k_pick, "k_clears_0.60": bool(ok),
       "rank_weights": [round(float(v), 4) for v in rank_prec.iloc[:k_pick]]}
(Q.OUT / "c0.json").write_text(json.dumps(out, indent=1)); df.to_csv(Q.OUT / "c0_slice_picks.csv", index=False)
print(json.dumps(out, indent=1))
