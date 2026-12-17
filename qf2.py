"""Step B (NEXT_PLAN.md): qf with summed messages (qf_sum), and qf with 40 epochs (qf_40).

    python3 qf2.py train ARM FOLD SEED      ARM: qf_sum | qf_40
    python3 qf2.py score ARM SEED

qf.py is imported, not edited, so the saved qf runs keep verifying.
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
import torch.nn as nn
import torch.nn.functional as F

import qf as Q
from model import RGCNLayer

OUT = Q.OUT / "step_b"
EPOCHS = {"qf_sum": 20, "qf_40": 40}


class SumRGCNLayer(RGCNLayer):
    """EvidenceDrop's layer with each relation's messages summed instead of averaged."""

    def forward(self, h, edges, n_nodes, weights=None):
        out = self.self_weight(h)
        for rid, (src, dst) in edges.items():
            messages = h.index_select(0, src)
            if weights is not None:
                messages = messages * weights[rid].unsqueeze(1)
            summed = torch.zeros((n_nodes, h.shape[1]), dtype=h.dtype).index_add(0, dst, messages)
            out = out + self.rel_weight[rid](summed)
        return out


def make_model(arm, seed):
    torch.manual_seed(seed)
    model = Q.QueryFirst(None)
    if arm == "qf_sum":
        layers = nn.ModuleList([SumRGCNLayer(Q.DIM, Q.DIM, Q.N_REL) for _ in range(Q.LAYERS)])
        for new, old in zip(layers, model.layers):
            new.load_state_dict(old.state_dict())  # identical initial weights to qf at the same seed
        model.layers = layers
    return model


def code_sha():
    return hashlib.sha256(b"".join(open(n, "rb").read() for n in ("qf2.py", "qf.py", "model.py"))).hexdigest()


def train(arm, k, seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    rows = Q.load_rows(k)
    by_draw = {d: [r for r in rows["train"] if r["draw"] == d] for d in Q.DRAWS}
    model = make_model(arm, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=Q.LR, weight_decay=Q.WD)
    rng = np.random.default_rng([seed, k, 5])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, EPOCHS[arm] + 1):
        draw = Q.DRAWS[(epoch - 1) % len(Q.DRAWS)]
        data = by_draw[draw]
        order = rng.permutation(len(data))
        losses = []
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
            losses.append(float(loss))
        model.eval()
        rec = [x[1] for x in Q.score_rows(model, kg, rows["slice"])]
        v = float(pd.DataFrame({"u": [r["u"] for r in rows["slice"]], "rec": rec}).groupby("u").rec.mean().mean())
        checks.append({"epoch": epoch, "loss": float(np.mean(losses)), "slice_recall20": v, "elapsed_s": time.time() - t0})
        print(f"{arm} fold {k} seed {seed} epoch {epoch} loss {np.mean(losses):.4f} slice {v:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"{arm}_fold{k}_seed{seed}.pt"
    torch.save(best[2], ck)
    (OUT / f"{arm}_fold{k}_seed{seed}.json").write_text(json.dumps({
        "arm": arm, "fold": k, "seed": seed, "epochs": EPOCHS[arm], "kept_epoch": best[1],
        "kept_slice_recall20": best[0], "checks": checks, "wall_s": time.time() - t0, "code_sha256": code_sha(),
        "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}))


def score(arm, seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    out = []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        m = json.loads((OUT / f"{arm}_fold{k}_seed{seed}.json").read_text())
        ck = OUT / f"{arm}_fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        assert m["code_sha256"] == code_sha(), "code changed since training"
        model = make_model(arm, seed)
        model.load_state_dict(torch.load(ck))
        model.eval()
        for name in ("test_hard", "test_clean"):
            for r, (hits, rec) in zip(rows[name], Q.score_rows(model, kg, rows[name])):
                out.append(dict(arm=arm, seed=seed, fold=k, condition=r["condition"], path=r["path"], group=r["group"],
                                draw=r["draw"], hits=hits, recall=rec))
        del rows
    pd.DataFrame(out).to_csv(OUT / f"rows_{arm}_seed{seed}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.args[0], int(a.args[1]), int(a.args[2]))
    else:
        score(a.args[0], int(a.args[1]))
