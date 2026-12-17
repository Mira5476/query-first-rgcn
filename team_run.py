"""The R-GCN on the team's exact protocol (TEAM_PLAN.md).

    python3 team_run.py train FOLD SEED STEPS [--threads 2]
    python3 team_run.py score SEED

The team's data.py and config.py are imported unchanged from TEAM_ROOT.
"""

from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(TEAM_ROOT))
from pathway_completion import config as C  # noqa: E402
from pathway_completion import data as D  # noqa: E402

from model import Encoder, SetModel  # noqa: E402

OUT = Path(__file__).parent / "out" / "team"
BATCH, N_NEG, LR, WEIGHT_DECAY, VALIDATE_EVERY, K = 64, 5, 1e-3, 1e-4, 50, 20
EVAL_DRAWS = (20, 21, 22, 23)
SLICE_SHARE = 0.15


class TeamGraph:
    """Proteins (kg.cand), functions, training pathways; memberships filtered per call."""

    def __init__(self, kg):
        self.kg = kg
        self.P = len(kg.cand)
        self.F = kg.G.shape[1]
        self.W = len(kg.train)
        self.n_nodes = self.P + self.F + self.W
        self.type_ids = torch.cat([torch.zeros(self.P), torch.ones(self.F), torch.full((self.W,), 2.0)]).long()
        pc = kg.P.tocoo()
        a, b = torch.as_tensor(pc.row, dtype=torch.long), torch.as_tensor(pc.col, dtype=torch.long)
        self.ppi = (a, b)  # kg.P is symmetric, so both directions are present
        gc = kg.G.tocoo()
        prot = torch.as_tensor(gc.row, dtype=torch.long)
        fn = torch.as_tensor(gc.col, dtype=torch.long) + self.P
        self.f2p, self.p2f = (fn, prot), (prot, fn)
        mc = kg.member[kg.train].tocoo()  # row = position in kg.train, col = protein
        self.memb_pos = torch.as_tensor(mc.row, dtype=torch.long)
        self.memb_prot = torch.as_tensor(mc.col, dtype=torch.long)
        self.group_of_pos = kg.groups[kg.train]
        self.pos_of_u = {int(u): i for i, u in enumerate(kg.train)}

    def edges(self, removed_positions) -> dict:
        mask = np.zeros(self.W, dtype=bool)
        mask[np.asarray(list(removed_positions), dtype=int)] = True
        keep = ~torch.as_tensor(mask)[self.memb_pos]
        pw = self.memb_pos[keep] + self.P + self.F
        pr = self.memb_prot[keep]
        return {0: self.ppi, 1: self.f2p, 2: self.p2f, 3: (pw, pr), 4: (pr, pw)}

    def group_positions(self, us) -> np.ndarray:
        groups = {int(self.kg.groups[u]) for u in us}
        return np.flatnonzero(np.isin(self.group_of_pos, list(groups)))


def team_recall(kg, scores: np.ndarray, q) -> tuple[int, float]:
    """The team's Recall@20: excluded proteins removed, ties broken by kg.tie."""
    allowed = np.setdiff1d(np.arange(len(kg.cand)), q.excluded)
    top = allowed[np.lexsort((kg.tie[allowed], -scores[allowed].astype(np.float64)))][:K]
    hits = int(np.isin(top, q.truth).sum())
    return hits, hits / q.hidden


def fold_parts(kg, k: int):
    """Held-out pathways, the inner slice and the training pathways for fold k."""
    test = [int(u) for u in kg.train if kg.folds[int(u)] == k]
    rest = [int(u) for u in kg.train if kg.folds[int(u)] != k]
    groups = sorted({int(kg.groups[u]) for u in rest})
    rng = np.random.default_rng([42, 2, k])
    chosen, count = set(), 0
    sizes = {g: sum(1 for u in rest if int(kg.groups[u]) == g) for g in groups}
    for i in rng.permutation(len(groups)):
        if count >= SLICE_SHARE * len(rest):
            break
        chosen.add(groups[i])
        count += sizes[groups[i]]
    sl = [u for u in rest if int(kg.groups[u]) in chosen]
    tr = [u for u in rest if int(kg.groups[u]) not in chosen]
    return test, sl, tr


def score_queries(model, tg, z, kg, us, kinds=("hard",), drop_odd=False):
    rows = []
    for u in us:
        for kind in kinds:
            for d in EVAL_DRAWS:
                q = D.make_query(kg, u, d, kind)
                qt = torch.as_tensor(q.clues, dtype=torch.long)
                with torch.no_grad():
                    s = model.score_candidates(z, qt, tg.P).numpy()
                    hits, rec = team_recall(kg, s, q)
                    row = {"path": int(kg.ids[u]), "u": u, "group": int(kg.groups[u]), "fold": kg.folds[u],
                           "condition": kind, "draw": d, "hits": hits, "recall": rec, "arm": "rgcn"}
                    rows.append(row)
                    if drop_odd:
                        cons = model.consistency(z, qt)
                        dropped = int(torch.argmin(cons))
                        keep = qt[torch.argsort(cons, descending=True)[:4]]
                        s2 = model.score_candidates(z, keep, tg.P).numpy()
                        h2, r2 = team_recall(kg, s2, q)
                        rows.append({**row, "arm": "rgcn_drop_odd", "hits": h2, "recall": r2,
                                     "dropped_is_substitute": float(dropped == q.replaced) if kind == "hard" else np.nan})
    return rows


def train(k: int, seed: int, steps: int, threads: int):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, k, 77])
    kg = D.load()
    tg = TeamGraph(kg)
    test, sl, tr = fold_parts(kg, k)
    held = {tg.pos_of_u[u] for u in test} | {tg.pos_of_u[u] for u in sl}
    val_edges = tg.edges(held)
    tr = np.array(tr)
    model = SetModel(tg.n_nodes)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, checks, history, t0 = (-1.0, None, None), [], [], time.time()
    for step in range(1, steps + 1):
        batch = rng.choice(tr, BATCH, replace=False)
        removed = held | set(tg.group_positions(batch).tolist())
        z = model.encoder(tg, tg.edges(removed))
        qv, pos, pb, neg = [], [], [], []
        for b, u in enumerate(batch):
            q = D.make_query(kg, int(u), 1000 + int(rng.integers(0, 10**9)), "hard")
            hidden = np.setdiff1d(q.truth, q.excluded)
            qv.append(model.query_vector(z, torch.as_tensor(q.clues, dtype=torch.long)))
            cand = rng.integers(0, tg.P, size=len(hidden) * N_NEG * 2)
            cand = cand[~np.isin(cand, np.r_[q.truth, q.excluded])][: len(hidden) * N_NEG]
            pos.append(hidden)
            pb.append(np.full(len(hidden), b))
            neg.append(cand)
        qv = torch.stack(qv)
        pos = torch.as_tensor(np.concatenate(pos), dtype=torch.long)
        pb = torch.as_tensor(np.concatenate(pb), dtype=torch.long)
        neg = torch.as_tensor(np.concatenate(neg), dtype=torch.long).view(-1, N_NEG)
        s_pos = (z.index_select(0, pos) * qv[pb]).sum(-1)
        s_neg = (z.index_select(0, neg.reshape(-1)).view(-1, N_NEG, z.shape[1]) * qv[pb].unsqueeze(1)).sum(-1)
        per_pair = F.softplus(s_neg - s_pos.unsqueeze(1)).mean(1)
        per_path = torch.zeros(BATCH).index_add(0, pb, per_pair) / torch.bincount(pb, minlength=BATCH)
        loss = per_path.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss))
        if step % VALIDATE_EVERY == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                zv = model.encoder(tg, val_edges)
            v = float(pd.DataFrame(score_queries(model, tg, zv, kg, sl)).groupby("u").recall.mean().mean())
            model.train()
            checks.append({"step": step, "slice_recall20": v, "loss": float(loss), "elapsed_s": time.time() - t0})
            print(f"team fold {k} seed {seed} step {step} loss {float(loss):.4f} slice R@20 {v:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if v > best[0]:
                best = (v, step, copy.deepcopy(model.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / f"fold{k}_seed{seed}.pt"
    torch.save(best[2], ckpt)
    code = hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in ("team_run.py", "model.py"))).hexdigest()
    team = hashlib.sha256(b"".join((TEAM_ROOT / "pathway_completion" / n).read_bytes() for n in ("data.py", "config.py"))).hexdigest()
    (OUT / f"fold{k}_seed{seed}.json").write_text(json.dumps({
        "fold": k, "seed": seed, "steps": steps, "threads": threads, "n_test": len(test), "n_slice": len(sl),
        "n_train": len(tr), "kept_step": best[1], "kept_slice_recall20": best[0], "checks": checks,
        "loss_history": history, "wall_s": time.time() - t0, "code_sha256": code, "team_code_sha256": team,
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "torch": torch.__version__}))
    print("kept step", best[1], "slice R@20", round(best[0], 4))


def score(seed: int):
    torch.set_num_threads(1)
    kg = D.load()
    tg = TeamGraph(kg)
    rows = []
    for k in range(C.FOLDS):
        m = json.loads((OUT / f"fold{k}_seed{seed}.json").read_text())
        ckpt = OUT / f"fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        model = SetModel(tg.n_nodes)
        model.load_state_dict(torch.load(ckpt))
        model.eval()
        test, _, _ = fold_parts(kg, k)
        with torch.no_grad():
            z = model.encoder(tg, tg.edges({tg.pos_of_u[u] for u in test}))
        rows += score_queries(model, tg, z, kg, test, kinds=("hard", "clean"), drop_odd=True)
        print(f"fold {k} scored", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"rows_seed{seed}.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("args", type=int, nargs="+")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.args[0], a.args[1], a.args[2], a.threads)
    else:
        score(a.args[0])
