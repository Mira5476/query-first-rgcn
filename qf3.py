"""QF40_PLAN.md: qf_sum trained for 40 epochs (qf_sum_40). Imports qf.py and qf2.py unchanged.

    python3 qf3.py train FOLD SEED
    python3 qf3.py score SEED
"""
from __future__ import annotations

import copy, hashlib, json, sys, time

import numpy as np, pandas as pd, torch

import qf as Q
import qf2

OUT = Q.OUT / "step_b40"
ARM, EPOCHS = "qf_sum_40", 40


def code_sha():
    return hashlib.sha256(b"".join(open(n, "rb").read() for n in ("qf3.py", "qf2.py", "qf.py", "model.py"))).hexdigest()


def train(k, seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    rows = Q.load_rows(k)
    for name in ("test_hard", "test_clean"):
        rows.pop(name)
    by_draw = {d: [r for r in rows["train"] if r["draw"] == d] for d in Q.DRAWS}
    model = qf2.make_model("qf_sum", seed)  # identical initial weights to qf_sum at this seed
    opt = torch.optim.AdamW(model.parameters(), lr=Q.LR, weight_decay=Q.WD)
    rng = np.random.default_rng([seed, k, 5])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, EPOCHS + 1):
        data = by_draw[Q.DRAWS[(epoch - 1) % len(Q.DRAWS)]]
        order = rng.permutation(len(data))
        losses = []
        model.train()
        for i in range(0, len(order), Q.BATCH):
            part = [data[j] for j in order[i:i + Q.BATCH]]
            loss = Q.pairwise_loss(model(Q.collate(part)), None, part)
            if loss is None:
                continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Q.CLIP)
            opt.step(); losses.append(float(loss))
        model.eval()
        rec = [x[1] for x in Q.score_rows(model, kg, rows["slice"])]
        v = float(pd.DataFrame({"u": [r["u"] for r in rows["slice"]], "rec": rec}).groupby("u").rec.mean().mean())
        checks.append({"epoch": epoch, "loss": float(np.mean(losses)), "slice_recall20": v, "elapsed_s": time.time() - t0})
        print(f"{ARM} fold {k} seed {seed} epoch {epoch} loss {np.mean(losses):.4f} slice {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"{ARM}_fold{k}_seed{seed}.pt"
    torch.save(best[2], ck)
    (OUT / f"{ARM}_fold{k}_seed{seed}.json").write_text(json.dumps({
        "arm": ARM, "fold": k, "seed": seed, "epochs": EPOCHS, "kept_epoch": best[1], "kept_slice_recall20": best[0],
        "checks": checks, "wall_s": time.time() - t0, "code_sha256": code_sha(),
        "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}))


def score(seed):
    torch.set_num_threads(1)
    kg = Q.D.load()
    out = []
    for k in range(Q.C.FOLDS):
        rows = Q.load_rows(k)
        m = json.loads((OUT / f"{ARM}_fold{k}_seed{seed}.json").read_text())
        ck = OUT / f"{ARM}_fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        assert m["code_sha256"] == code_sha(), "code changed since training"
        model = qf2.make_model("qf_sum", seed); model.load_state_dict(torch.load(ck)); model.eval()
        for name in ("test_hard", "test_clean"):
            for r, (hits, rec) in zip(rows[name], Q.score_rows(model, kg, rows[name])):
                out.append(dict(arm=ARM, seed=seed, fold=k, condition=r["condition"], path=r["path"], group=r["group"],
                                draw=r["draw"], hits=hits, recall=rec))
        del rows
    pd.DataFrame(out).to_csv(OUT / f"rows_{ARM}_seed{seed}.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    else:
        score(int(sys.argv[2]))
