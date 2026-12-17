"""Independent check of the team-protocol rows: rebuild queries and recompute hits with a plain sort."""
import json, sys, numpy as np, pandas as pd, torch
import team_run as T
torch.set_num_threads(2)
kg = T.D.load(); tg = T.TeamGraph(kg)
rows = pd.read_csv(T.OUT / "rows_seed11.csv")
sub = rows[rows.arm == "rgcn"].sample(40, random_state=7)
worst = 0
for k, g in sub.groupby("fold"):
    m = T.SetModel(tg.n_nodes); m.load_state_dict(torch.load(T.OUT / f"fold{k}_seed11.pt")); m.eval()
    test = [u for u in kg.train if kg.folds[int(u)] == k]
    with torch.no_grad():
        z = m.encoder(tg, tg.edges([tg.pos_of_u[int(u)] for u in test]))
    for _, r in g.iterrows():
        q = T.D.make_query(kg, int(r.u), int(r.draw), r.condition)
        s = (z[: tg.P] @ (z[torch.as_tensor(q.clues)].mean(0) * m.w)).detach().numpy().astype(float)
        s[q.excluded] = -np.inf
        top = np.argsort(-s, kind="stable")[:20]
        hits = len(set(top.tolist()) & set(q.truth.tolist()))
        worst = max(worst, abs(hits - r.hits))
print("max hit-count difference over 40 rows:", worst)
print("held-out pathways per fold:", rows[rows.arm=="rgcn"].groupby("fold").path.nunique().to_dict())
for k in range(5):
    m = json.load(open(T.OUT / f"fold{k}_seed11.json"))
    print(k, "kept", m["kept_step"], "slice", round(m["kept_slice_recall20"], 3), "min", round(m["wall_s"]/60, 1))
