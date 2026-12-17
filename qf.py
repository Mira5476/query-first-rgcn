"""The query-first R-GCN on the team's candidate lists and local graphs (QF_PLAN.md).

    python3 qf.py rows FOLD                 build and cache the fold's query graphs
    python3 qf.py train ARM FOLD SEED       arm: qf | qf_text | qf_text_shuffled
    python3 qf.py score ARM SEED            held-out folds, hard and clean
    python3 qf.py rescore_rgcn SEED         the earlier team-protocol R-GCN on the same lists
"""

from __future__ import annotations
from settings import TEAM_ROOT, DATA, SAPBERT_DIR  # noqa: E402,F401  (paths; puts the team package on sys.path)

import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(TEAM_ROOT))
from pathway_completion import config as C  # noqa: E402
from pathway_completion import data as D  # noqa: E402
from pathway_completion import retrieval as R  # noqa: E402

from model import RGCNLayer  # noqa: E402  (EvidenceDrop's layer, copied verbatim)

OUT = Path(__file__).parent / "out" / "qf"
SAPBERT = SAPBERT_DIR
ID_MAP = DATA / "protein_index_to_id.csv"
DRAWS = (20, 21, 22, 23)
N_REL = 6  # membership (also the query attachment), interaction, function, and their inverses
DIM, LAYERS, BATCH, LR, WD, CLIP, EPOCHS = 64, 6, 32, 1e-3, 1e-4, 1.0, 20
SLICE_SHARE = 0.15


# ---------------------------------------------------------------------------
# Rows: the team's query, list and local graph for each (pathway, draw, condition)
# ---------------------------------------------------------------------------
def fold_parts(kg, k):
    test = [int(u) for u in kg.train if kg.folds[int(u)] == k]
    rest = [int(u) for u in kg.train if kg.folds[int(u)] != k]
    groups = sorted({int(kg.groups[u]) for u in rest})
    sizes = {g: sum(1 for u in rest if int(kg.groups[u]) == g) for g in groups}
    rng = np.random.default_rng([42, 2, k])
    chosen, count = set(), 0
    for i in rng.permutation(len(groups)):
        if count >= SLICE_SHARE * len(rest):
            break
        chosen.add(groups[i])
        count += sizes[groups[i]]
    sl = [u for u in rest if int(kg.groups[u]) in chosen]
    tr = [u for u in rest if int(kg.groups[u]) not in chosen]
    return test, sl, tr


def build_row(kg, u, draw, condition, k):
    """The team's build_row, without MOTIF: query, list, and backbone.query_graph's triples."""
    q = D.make_query(kg, u, draw, "clean" if condition == "clean" else "hard")
    m = kg.masked_membership(u, (k,))
    r = R.retrieve(kg, q.clues, m)
    pool = r["pool"]
    proteins = np.r_[q.clues, pool]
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
        np.array([[0, 1 + i, 0] for i in range(C.N_CLUES)])]).astype(np.int64)
    src = np.r_[triples[:, 0], triples[:, 1]]
    dst = np.r_[triples[:, 1], triples[:, 0]]
    rel = np.r_[triples[:, 2], triples[:, 2] + 3]
    visible = ~np.isin(pool, q.excluded)
    return dict(u=u, path=int(kg.ids[u]), group=int(kg.groups[u]), fold=int(kg.folds[u]), draw=draw,
                condition=condition, n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n,
                src=src, dst=dst, rel=rel.astype(np.int8), proteins=proteins, pool=pool, clues=q.clues,
                visible=visible, target=np.isin(pool, q.truth) & visible, den=q.hidden)


def rows_file(k):
    return OUT / f"rows_fold{k}.pkl"


def build_rows(k):
    kg = D.load()
    test, sl, tr = fold_parts(kg, k)
    t0 = time.time()
    rows = {"train": [], "slice": [], "test_hard": [], "test_clean": []}
    for name, us, cond in (("train", tr, "hard"), ("slice", sl, "hard"), ("test_hard", test, "hard"),
                           ("test_clean", test, "clean")):
        for u in us:
            for d in DRAWS:
                rows[name].append(build_row(kg, u, d, cond, k))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(rows_file(k), "wb") as f:
        pickle.dump(rows, f)
    print(f"fold {k}: " + ", ".join(f"{n} {len(v)}" for n, v in rows.items()) + f" ({time.time() - t0:.0f}s)")


def load_rows(k):
    with open(rows_file(k), "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Text features
# ---------------------------------------------------------------------------
def text_matrix(kg, shuffled: bool) -> torch.Tensor:
    ids = json.loads((SAPBERT / "node_ids.json").read_text())
    row_of = {k: i for i, k in enumerate(ids)}
    mp = pd.read_csv(ID_MAP)
    idmap = dict(zip(mp["index"].astype(int), mp["id"].astype(str)))
    X = np.load(SAPBERT / "cls_raw.npy")
    T = np.zeros((len(kg.cand), X.shape[1]), dtype=np.float32)
    have = []
    for i, c in enumerate(kg.cand):
        j = row_of.get(f"protein:NCBI:{idmap.get(int(c))}")
        if j is not None:
            T[i] = X[j] / np.linalg.norm(X[j])
            have.append(i)
    have = np.array(have)
    if shuffled:
        T[have] = T[have[np.random.default_rng(99).permutation(len(have))]]
    return torch.as_tensor(T)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class QueryFirst(nn.Module):
    """Starts from the query node; no per-node vectors. EvidenceDrop's R-GCN layer, six deep."""

    def __init__(self, text: torch.Tensor | None = None):
        super().__init__()
        self.query = nn.Parameter(torch.randn(DIM) * 0.1)
        self.layers = nn.ModuleList([RGCNLayer(DIM, DIM, N_REL) for _ in range(LAYERS)])
        self.norms = nn.ModuleList([nn.LayerNorm(DIM) for _ in range(LAYERS)])
        self.head = nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, 1))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.self_weight.weight)
            for w in layer.rel_weight:
                nn.init.xavier_uniform_(w.weight)
        self.text = None
        if text is not None:
            self.register_buffer("text_matrix", text, persistent=False)
            self.text = nn.Linear(text.shape[1], DIM)  # created last, so shared parameters pair across arms

    def forward(self, batch):
        N = batch["n_nodes"]
        boundary = torch.zeros(N, DIM)
        boundary[batch["query_nodes"]] = self.query
        h = boundary.clone()
        if self.text is not None:
            h = h.index_add(0, batch["protein_nodes"], self.text(self.text_matrix[batch["protein_ids"]]))
        for layer, norm in zip(self.layers, self.norms):
            out = layer(h, batch["edges"], N) + boundary
            h = h + F.relu(norm(out))
        return self.head(h[batch["cand_nodes"]]).squeeze(-1)


def collate(rows):
    """Disjoint union of query graphs."""
    offset, src, dst, rel = 0, [], [], []
    qn, pn, pid, cn, crow = [], [], [], [], []
    for i, r in enumerate(rows):
        src.append(r["src"] + offset)
        dst.append(r["dst"] + offset)
        rel.append(r["rel"])
        qn.append(offset)
        pn.append(offset + 1 + np.arange(r["n_prot"]))
        pid.append(r["proteins"])
        cn.append(offset + 1 + C.N_CLUES + np.arange(len(r["pool"])))
        crow.append(np.full(len(r["pool"]), i))
        offset += r["n_nodes"]
    src, dst, rel = np.concatenate(src), np.concatenate(dst), np.concatenate(rel)
    edges = {}
    for k in range(N_REL):
        sel = rel == k
        if sel.any():
            edges[k] = (torch.as_tensor(src[sel]), torch.as_tensor(dst[sel]))
    t = lambda a: torch.as_tensor(np.concatenate(a))  # noqa: E731
    return dict(n_nodes=offset, edges=edges, query_nodes=torch.as_tensor(qn), protein_nodes=t(pn),
                protein_ids=t(pid), cand_nodes=t(cn), cand_row=t(crow))


def pairwise_loss(scores, batch, rows):
    losses, start = [], 0
    for r in rows:
        s = scores[start:start + len(r["pool"])]
        start += len(r["pool"])
        pos = torch.as_tensor(r["target"])
        neg = torch.as_tensor(r["visible"] & ~r["target"])
        if pos.any() and neg.any():
            losses.append(F.softplus(s[neg][None, :] - s[pos][:, None]).mean())
    return torch.stack(losses).mean() if losses else None


def team_recall(kg, row, s):
    vis = np.flatnonzero(row["visible"])
    top = np.lexsort((kg.tie[row["pool"][vis]], -np.asarray(s, dtype=np.float64)[vis]))[:C.TOP_K]
    hits = int(row["target"][vis][top].sum())
    return hits, hits / row["den"]


@torch.no_grad()
def score_rows(model, kg, rows, chunk=64):
    out = []
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        s = model(collate(part)).numpy()
        start = 0
        for r in part:
            sr = s[start:start + len(r["pool"])]
            start += len(r["pool"])
            out.append(team_recall(kg, r, sr))
    return out


def make_model(arm, kg, seed):
    torch.manual_seed(seed)
    text = None if arm == "qf" else text_matrix(kg, shuffled=(arm == "qf_text_shuffled"))
    return QueryFirst(text)


def code_sha():
    return hashlib.sha256(b"".join((Path(__file__).parent / n).read_bytes() for n in ("qf.py", "model.py"))).hexdigest()


def train(arm, k, seed, epochs=EPOCHS, threads=1):
    torch.set_num_threads(threads)
    kg = D.load()
    rows = load_rows(k)
    by_draw = {d: [r for r in rows["train"] if r["draw"] == d] for d in DRAWS}
    model = make_model(arm, kg, seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    rng = np.random.default_rng([seed, k, 5])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, epochs + 1):
        draw = DRAWS[(epoch - 1) % len(DRAWS)]
        data = by_draw[draw]
        order = rng.permutation(len(data))
        losses = []
        model.train()
        for i in range(0, len(order), BATCH):
            part = [data[j] for j in order[i:i + BATCH]]
            loss = pairwise_loss(model(collate(part)), None, part)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            losses.append(float(loss))
        model.eval()
        rec = [x[1] for x in score_rows(model, kg, rows["slice"])]
        v = float(pd.DataFrame({"u": [r["u"] for r in rows["slice"]], "rec": rec}).groupby("u").rec.mean().mean())
        checks.append({"epoch": epoch, "draw": draw, "loss": float(np.mean(losses)), "slice_recall20": v,
                       "elapsed_s": time.time() - t0})
        print(f"{arm} fold {k} seed {seed} epoch {epoch} loss {np.mean(losses):.4f} slice R@20 {v:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    run = OUT / "runs"
    run.mkdir(parents=True, exist_ok=True)
    ck = run / f"{arm}_fold{k}_seed{seed}.pt"
    torch.save(best[2], ck)
    (run / f"{arm}_fold{k}_seed{seed}.json").write_text(json.dumps({
        "arm": arm, "fold": k, "seed": seed, "epochs": epochs, "kept_epoch": best[1], "kept_slice_recall20": best[0],
        "checks": checks, "wall_s": time.time() - t0, "code_sha256": code_sha(),
        "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
        "n_train": len(rows["train"]), "n_slice": len(rows["slice"])}))
    print("kept epoch", best[1], "slice", round(best[0], 4))


def score(arm, seed):
    torch.set_num_threads(1)
    kg = D.load()
    out = []
    for k in range(C.FOLDS):
        rows = load_rows(k)
        run = OUT / "runs"
        m = json.loads((run / f"{arm}_fold{k}_seed{seed}.json").read_text())
        ck = run / f"{arm}_fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        assert m["code_sha256"] == code_sha(), "code changed since training"
        model = make_model(arm, kg, seed)
        model.load_state_dict(torch.load(ck), strict=False)
        model.eval()
        for name in ("test_hard", "test_clean"):
            for r, (hits, rec) in zip(rows[name], score_rows(model, kg, rows[name])):
                out.append(dict(arm=arm, seed=seed, fold=k, condition=r["condition"], path=r["path"], group=r["group"],
                                draw=r["draw"], hits=hits, recall=rec))
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"rows_{arm}_seed{seed}.csv", index=False)
    print(arm, seed, df.groupby("condition").recall.mean().round(4).to_dict())


def rescore_rgcn(seed):
    """The earlier team-protocol R-GCN checkpoints, scored on the same lists."""
    import team_run as T
    from model import SetModel
    kg = D.load()
    tg = T.TeamGraph(kg)
    out = []
    for k in range(C.FOLDS):
        rows = load_rows(k)
        mm = json.loads((T.OUT / f"fold{k}_seed{seed}.json").read_text())
        ck = T.OUT / f"fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == mm["checkpoint_sha256"]
        model = SetModel(tg.n_nodes)
        model.load_state_dict(torch.load(ck))
        model.eval()
        test, _, _ = fold_parts(kg, k)
        with torch.no_grad():
            z = model.encoder(tg, tg.edges({tg.pos_of_u[u] for u in test}))
        for name in ("test_hard", "test_clean"):
            for r in rows[name]:
                with torch.no_grad():
                    s_all = model.score_candidates(z, torch.as_tensor(r["clues"], dtype=torch.long), tg.P).numpy()
                hits, rec = team_recall(kg, r, s_all[r["pool"]])
                out.append(dict(arm="rgcn_on_list", seed=seed, fold=k, condition=r["condition"], path=r["path"],
                                group=r["group"], draw=r["draw"], hits=hits, recall=rec))
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"rows_rgcn_on_list_seed{seed}.csv", index=False)
    print("rgcn_on_list", df.groupby("condition").recall.mean().round(4).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "rows":
        build_rows(int(a.args[0]))
    elif a.cmd == "train":
        train(a.args[0], int(a.args[1]), int(a.args[2]), a.epochs, a.threads)
    elif a.cmd == "score":
        score(a.args[0], int(a.args[1]))
    elif a.cmd == "rescore_rgcn":
        rescore_rgcn(int(a.args[0]))
