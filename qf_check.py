"""Independent check: rebuild 30 held-out queries from scratch (not the cache), rescore with the saved checkpoints,
and recompute hits with a plain ranking; compare with the saved rows."""
import json, numpy as np, pandas as pd, torch
import qf as Q
torch.set_num_threads(2)
kg = Q.D.load()
worst, n = 0, 0
for arm in ("qf", "qf_text"):
    saved = pd.read_csv(Q.OUT / f"rows_{arm}_seed17.csv")
    for _, r in saved.sample(15, random_state=3).iterrows():
        u = int(np.flatnonzero(kg.ids == r.path)[0])
        row = Q.build_row(kg, u, int(r.draw), r.condition, int(r.fold))
        m = Q.make_model(arm, kg, 17)
        m.load_state_dict(torch.load(Q.OUT / "runs" / f"{arm}_fold{int(r.fold)}_seed17.pt"), strict=False); m.eval()
        with torch.no_grad():
            s = m(Q.collate([row])).numpy()
        vis = np.flatnonzero(row["visible"])
        order = sorted(vis, key=lambda i: (-float(s[i]), kg.tie[row["pool"][i]]))[:20]
        hits = int(row["target"][order].sum())
        worst = max(worst, abs(hits - r.hits)); n += 1
print(f"max hit difference over {n} rebuilt queries:", worst)
for a in ("qf", "qf_text", "qf_text_shuffled"):
    shas = {json.load(open(f))["code_sha256"] for f in (Q.OUT / "runs").glob(f"{a}_fold*_seed*.json")}
    eps = [json.load(open(f))["kept_epoch"] for f in (Q.OUT / "runs").glob(f"{a}_fold*_seed*.json")]
    print(a, "runs", len(eps), "code fingerprints", len(shas), "kept epochs", min(eps), "-", max(eps), "median", int(np.median(eps)))
