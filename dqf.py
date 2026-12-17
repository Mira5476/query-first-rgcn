"""Step C: the denoising query-first model (C_PLAN.md and its amendments).

    python3 dqf.py train FOLD SEED
    python3 dqf.py infer ARM SEED        ARM: dqf | dqf_hard | qfsum_rounds  (three rounds, hard and clean)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

import qf as Q
import qf2
from qf2 import SumRGCNLayer  # noqa: F401  (qf_sum's layer)

OUT = Q.OUT / "dqf"
C0 = json.loads((Q.OUT / "c0.json").read_text())
K_PICK = C0["k"]
RANK_W = np.array(C0["rank_weights"], dtype=np.float32)
ROUNDS = 3


# ---------------------------------------------------------------------------
# Weighted attachment
# ---------------------------------------------------------------------------
def attach(row, extra_nodes, extra_w):
    """Copy of row with the query node also linked to extra_nodes (local ids) at weights extra_w."""
    r = dict(row)
    n = len(extra_nodes)
    r["src"] = np.r_[row["src"], np.zeros(n, np.int64), extra_nodes]
    r["dst"] = np.r_[row["dst"], extra_nodes, np.zeros(n, np.int64)]
    r["rel"] = np.r_[row["rel"], np.zeros(n, np.int8), np.full(n, 3, np.int8)]
    r["w"] = np.r_[row.get("w", np.ones(len(row["src"]), np.float32)), extra_w, extra_w].astype(np.float32)
    return r


def collate(rows):
    b = Q.collate(rows)
    w = np.concatenate([r.get("w", np.ones(len(r["src"]), np.float32)) for r in rows])
    rel = np.concatenate([r["rel"] for r in rows])
    b["weights"] = {k: torch.as_tensor(w[rel == k]) for k in b["edges"]}
    return b


def forward(model, batch):
    """qf_sum's forward, with per-edge weights passed to every layer."""
    N = batch["n_nodes"]
    boundary = torch.zeros(N, Q.DIM)
    boundary[batch["query_nodes"]] = model.query
    h = boundary.clone()
    for layer, norm in zip(model.layers, model.norms):
        h = h + torch.relu(norm(layer(h, batch["edges"], N, batch["weights"]) + boundary))
    return model.head(h[batch["cand_nodes"]]).squeeze(-1)


def corrupt(row, rng):
    """Attach 0-6 listed hidden members and 0-3 listed non-members at weights U(0.3, 1)."""
    pos = np.flatnonzero(row["target"])
    neg = np.flatnonzero(row["visible"] & ~row["target"])
    a = rng.choice(pos, min(len(pos), int(rng.integers(0, 7))), replace=False) if len(pos) else np.zeros(0, int)
    b = rng.choice(neg, min(len(neg), int(rng.integers(0, 4))), replace=False) if len(neg) else np.zeros(0, int)
    chosen = np.r_[a, b].astype(np.int64)
    w = rng.uniform(0.3, 1.0, len(chosen)).astype(np.float32)
    r = attach(row, 1 + Q.C.N_CLUES + chosen, w)
    keep = np.ones(len(row["pool"]), bool)
    keep[chosen] = False  # attached proteins leave the loss
    r["target"] = row["target"] & keep
    r["visible"] = row["visible"] & keep
    return r


def code_sha():
    return hashlib.sha256(b"".join(open(n, "rb").read() for n in ("dqf.py", "qf2.py", "qf.py", "model.py"))).hexdigest()


def train(k, seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    rows = Q.load_rows(k)
    for name in ("test_hard", "test_clean"):
        rows.pop(name)
    by_draw = {d: [r for r in rows["train"] if r["draw"] == d] for d in Q.DRAWS}
    model = qf2.make_model("qf_sum", seed)
    opt = torch.optim.AdamW(model.parameters(), lr=Q.LR, weight_decay=Q.WD)
    rng = np.random.default_rng([seed, k, 5])
    crng = np.random.default_rng([seed, k, 6])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, Q.EPOCHS + 1):
        data = by_draw[Q.DRAWS[(epoch - 1) % len(Q.DRAWS)]]
        order = rng.permutation(len(data))
        losses = []
        model.train()
        for i in range(0, len(order), Q.BATCH):
            part = [corrupt(data[j], crng) for j in order[i:i + Q.BATCH]]
            loss = Q.pairwise_loss(forward(model, collate(part)), None, part)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Q.CLIP)
            opt.step()
            losses.append(float(loss))
        model.eval()
        rec = [x[1] for x in Q.score_rows(model, kg, rows["slice"])]  # plain round 1 on the slice
        v = float(pd.DataFrame({"u": [r["u"] for r in rows["slice"]], "rec": rec}).groupby("u").rec.mean().mean())
        checks.append({"epoch": epoch, "loss": float(np.mean(losses)), "slice_recall20": v, "elapsed_s": time.time() - t0})
        print(f"dqf fold {k} seed {seed} epoch {epoch} loss {np.mean(losses):.4f} slice {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"dqf_fold{k}_seed{seed}.pt"
    torch.save(best[2], ck)
    (OUT / f"dqf_fold{k}_seed{seed}.json").write_text(json.dumps({
        "fold": k, "seed": seed, "kept_epoch": best[1], "kept_slice_recall20": best[0], "checks": checks,
        "wall_s": time.time() - t0, "code_sha256": code_sha(), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}))


# ---------------------------------------------------------------------------
# Three-round inference
# ---------------------------------------------------------------------------
def build_graph(kg, row, attached, att_w, m):
    """Local graph for inputs = the row's five clues (weight 1) + attached picks; list rebuilt from all of them."""
    inputs = np.r_[row["clues"], attached].astype(np.int64)
    r = Q.R.retrieve(kg, inputs, m)
    pool = np.r_[attached, r["pool"]].astype(np.int64)  # attached picks stay candidates
    proteins = np.r_[row["clues"], pool]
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
    g = dict(n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n, proteins=proteins, pool=pool,
             src=np.r_[triples[:, 0], triples[:, 1]], dst=np.r_[triples[:, 1], triples[:, 0]],
             rel=np.r_[triples[:, 2], triples[:, 2] + 3].astype(np.int8))
    truth = kg.member[row["u"]].indices
    excluded = row["excluded"]
    g["visible"] = ~np.isin(pool, excluded)
    g["target"] = np.isin(pool, truth) & g["visible"]
    g["den"] = row["den"]
    att_nodes = 1 + Q.C.N_CLUES + np.arange(len(attached))
    return attach(g, att_nodes, att_w) if len(attached) else g


def top_new(kg, g, s, exclude, k):
    vis = np.flatnonzero(g["visible"] & ~np.isin(g["pool"], exclude))
    order = np.lexsort((kg.tie[g["pool"][vis]], -np.asarray(s, dtype=np.float64)[vis]))
    return g["pool"][vis[order[:k]]]


def recall(kg, g, s):
    return Q.team_recall(kg, g, s)


def infer(arm, seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    out, picks_log = [], []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        if arm == "qfsum_rounds":
            ck = qf2.OUT / f"qf_sum_fold{k}_seed{seed}.pt"
            man = json.loads((qf2.OUT / f"qf_sum_fold{k}_seed{seed}.json").read_text())
        else:
            ck = OUT / f"dqf_fold{k}_seed{seed}.pt"
            man = json.loads((OUT / f"dqf_fold{k}_seed{seed}.json").read_text())
            assert man["code_sha256"] == code_sha(), "code changed since training"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == man["checkpoint_sha256"]
        model = qf2.make_model("qf_sum", seed)
        model.load_state_dict(torch.load(ck))
        model.eval()
        for name in ("test_hard", "test_clean"):
            for row in rows[name]:
                q = Q.D.make_query(kg, row["u"], row["draw"], "clean" if row["condition"] == "clean" else "hard")
                row = dict(row, excluded=q.excluded)
                m = kg.masked_membership(row["u"], (k,))
                attached, att_w = np.zeros(0, np.int64), np.zeros(0, np.float32)
                g = dict(row)
                for rnd in range(1, ROUNDS + 1):
                    if rnd > 1:
                        g = build_graph(kg, row, attached, att_w, m)
                    with torch.no_grad():
                        s = forward(model, collate([g])).numpy()
                    hits, rec = recall(kg, g, s)
                    out.append(dict(arm=arm, seed=seed, fold=k, condition=row["condition"], path=row["path"],
                                    group=row["group"], draw=row["draw"], round=rnd, hits=hits, recall=rec,
                                    list_len=len(g["pool"]), members_on_list=int(g["target"].sum())))
                    if rnd < ROUNDS:
                        new = top_new(kg, g, s, np.r_[attached, row["clues"]], K_PICK)
                        w = np.ones(len(new), np.float32) if arm == "dqf_hard" else RANK_W[:len(new)]
                        picks_log.append(dict(arm=arm, seed=seed, condition=row["condition"], round=rnd,
                                              precision=float(np.isin(new, kg.member[row["u"]].indices).mean())))
                        attached = np.r_[attached, new].astype(np.int64)
                        att_w = np.r_[att_w, w].astype(np.float32)
        del rows
        print(f"{arm} seed {seed} fold {k} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / f"rows_{arm}_seed{seed}.csv", index=False)
    pd.DataFrame(picks_log).to_csv(OUT / f"picks_{arm}_seed{seed}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "train":
        train(int(a.args[0]), int(a.args[1]))
    else:
        infer(a.args[0], int(a.args[1]))
