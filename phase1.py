"""Phase 1 (PHASE1_PLAN.md): one-change arms against qf_sum_40, and the combined arm.

    python3 phase1.py rows FOLD              build the compact wide-list rows (cuts 256 and 512) for one fold
    python3 phase1.py train ARM FOLD SEED    ARM: ep80 | listwise | list256 | list512 | w128 | combined
    python3 phase1.py score ARM SEED         held-out folds, hard and clean
    python3 phase1.py checks                 builder and row checks (no held-out query is scored)

qf.py, qf2.py and model.py are imported unchanged; the reference is qf_sum_40 (qf3.py), not retrained.
"""
from __future__ import annotations

import copy, hashlib, json, pickle, resource, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F

import qf as Q
import qf2
from model import RGCNLayer

OUT = Q.OUT.parent / "phase1"
SEEDS = (11, 17, 31)
CUTS = (256, 512)
ARMS = {
    "ep80": dict(epochs=80, loss="pairwise", cut=None, dim=64),
    "listwise": dict(epochs=40, loss="listwise", cut=None, dim=64),
    "list256": dict(epochs=40, loss="pairwise", cut=256, dim=64),
    "list512": dict(epochs=40, loss="pairwise", cut=512, dim=64),
    "w128": dict(epochs=40, loss="pairwise", cut=None, dim=128),
}


def config(arm):
    if arm == "combined":
        return json.loads((OUT / "combined_config.json").read_text())["config"]
    return ARMS[arm]


def code_sha():
    return hashlib.sha256(b"".join(open(n, "rb").read() for n in ("phase1.py", "qf2.py", "qf.py", "model.py"))).hexdigest()


# ---------------------------------------------------------------- model at any width
class QueryFirstD(nn.Module):
    """qf.QueryFirst (no text) with the width as a parameter; built in the same order."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.query = nn.Parameter(torch.randn(d) * 0.1)
        self.layers = nn.ModuleList([RGCNLayer(d, d, Q.N_REL) for _ in range(Q.LAYERS)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(Q.LAYERS)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.self_weight.weight)
            for w in layer.rel_weight:
                nn.init.xavier_uniform_(w.weight)

    def forward(self, batch):
        N = batch["n_nodes"]
        boundary = torch.zeros(N, self.d)
        boundary[batch["query_nodes"]] = self.query
        h = boundary.clone()
        for layer, norm in zip(self.layers, self.norms):
            out = layer(h, batch["edges"], N) + boundary
            h = h + F.relu(norm(out))
        return self.head(h[batch["cand_nodes"]]).squeeze(-1)


def build_model(d, seed):
    """qf2.make_model("qf_sum", seed)'s construction at width d."""
    torch.manual_seed(seed)
    model = QueryFirstD(d)
    layers = nn.ModuleList([qf2.SumRGCNLayer(d, d, Q.N_REL) for _ in range(Q.LAYERS)])
    for new, old in zip(layers, model.layers):
        new.load_state_dict(old.state_dict())
    model.layers = layers
    return model


def make_model(cfg, seed):
    return qf2.make_model("qf_sum", seed) if cfg["dim"] == 64 else build_model(cfg["dim"], seed)


# ---------------------------------------------------------------- losses
def listwise_loss(scores, rows):
    """Softmax over each query's visible candidates; mean over listed members of -log p (uniform target)."""
    losses, start = [], 0
    for r in rows:
        s = scores[start:start + len(r["pool"])]
        start += len(r["pool"])
        vis = torch.as_tensor(r["visible"])
        pos = torch.as_tensor(r["target"])[vis]
        if pos.any():
            losses.append(-torch.log_softmax(s[vis], 0)[pos].mean())
    return torch.stack(losses).mean() if losses else None


def loss_fn(cfg, scores, rows):
    return Q.pairwise_loss(scores, None, rows) if cfg["loss"] == "pairwise" else listwise_loss(scores, rows)


# ---------------------------------------------------------------- wide-list rows (compact)
def wide_order(kg, r, excluded):
    """retrieval.wide_pool's ordering, uncut: better of vote and walk rank, ties by vote rank."""
    eligible = np.setdiff1d(np.arange(len(kg.cand)), excluded)
    key = r["best"][eligible].astype(np.int64) * (2 * len(kg.cand)) + r["by_vote"][eligible]
    return eligible[np.argsort(key, kind="stable")]


def compact_row(kg, q, m, pool, meta):
    """qf.build_row's graph for a given list, stored as int32 triples (inverses rebuilt by expand)."""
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
        np.array([[0, 1 + i, 0] for i in range(Q.C.N_CLUES)])]).astype(np.int64)
    assert triples.max() < 2**31
    visible = ~np.isin(pool, q.excluded)
    return dict(meta, n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n, triples=triples.astype(np.int32),
                proteins=proteins.astype(np.int32), pool=pool.astype(np.int32), clues=q.clues,
                visible=visible, target=np.isin(pool, q.truth) & visible, den=q.hidden)


def expand(r):
    """A compact row as qf.build_row lays it out (int64 indices, int8 relations)."""
    if "src" in r:
        return r
    t = r["triples"].astype(np.int64)
    out = {k: v for k, v in r.items() if k != "triples"}
    out.update(src=np.r_[t[:, 0], t[:, 1]], dst=np.r_[t[:, 1], t[:, 0]], rel=np.r_[t[:, 2], t[:, 2] + 3].astype(np.int8),
               proteins=r["proteins"].astype(np.int64), pool=r["pool"].astype(np.int64))
    return out


def wide_file(cut, k):
    return OUT / f"rows_w{cut}_fold{k}.pkl"


def build_wide_rows(k):
    kg = Q.D.load()
    test, sl, tr = Q.fold_parts(kg, k)
    t0 = time.time()
    rows = {c: {"train": [], "slice": [], "test_hard": [], "test_clean": []} for c in CUTS}
    cover = []
    for name, us, cond in (("train", tr, "hard"), ("slice", sl, "hard"), ("test_hard", test, "hard"),
                           ("test_clean", test, "clean")):
        for u in us:
            m = kg.masked_membership(u, (k,))
            for d in Q.DRAWS:
                q = Q.D.make_query(kg, u, d, "clean" if cond == "clean" else "hard")
                r = Q.R.retrieve(kg, q.clues, m)
                order = wide_order(kg, r, q.excluded)
                meta = dict(u=u, path=int(kg.ids[u]), group=int(kg.groups[u]), fold=int(kg.folds[u]), draw=d, condition=cond)
                hidden = np.setdiff1d(q.truth, q.excluded)
                rec = dict(part=name, fold=k, condition=cond, path=meta["path"], group=meta["group"], draw=d, hidden=len(hidden),
                           listed_115=int(np.isin(r["pool"], hidden).sum()))
                for c in CUTS:
                    pool = np.sort(order[:c])
                    rows[c][name].append(compact_row(kg, q, m, pool, meta))
                    rec[f"listed_{c}"] = int(np.isin(pool, hidden).sum())
                cover.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    for c in CUTS:
        with open(wide_file(c, k), "wb") as f:
            pickle.dump(rows[c], f, protocol=5)
    pd.DataFrame(cover).to_csv(OUT / f"coverage_fold{k}.csv", index=False)
    (OUT / f"rows_fold{k}.done").write_text(json.dumps({"seconds": time.time() - t0, "code_sha256": code_sha(),
                                                         "counts": {n: len(v) for n, v in rows[CUTS[0]].items()}}))
    print(f"fold {k}: wide rows built in {time.time() - t0:.0f}s", flush=True)


def load_arm_rows(cfg, k, parts):
    if cfg["cut"] is None:
        rows = Q.load_rows(k)
    else:
        while not (OUT / f"rows_fold{k}.done").exists():  # the queue builds rows first; wait if a build is still running
            time.sleep(30)
        with open(wide_file(cfg["cut"], k), "rb") as f:
            rows = pickle.load(f)
    return {p: rows[p] for p in parts}


def score_list(model, kg, rows, chunk=64):
    out = []
    for i in range(0, len(rows), chunk):
        out += Q.score_rows(model, kg, [expand(r) for r in rows[i:i + chunk]], chunk=chunk)
    return out


# ---------------------------------------------------------------- training and scoring
def train(arm, k, seed):
    cfg = config(arm)
    torch.set_num_threads(1)
    kg = Q.D.load()
    rows = load_arm_rows(cfg, k, ("train", "slice"))
    by_draw = {d: [r for r in rows["train"] if r["draw"] == d] for d in Q.DRAWS}
    model = make_model(cfg, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=Q.LR, weight_decay=Q.WD)
    rng = np.random.default_rng([seed, k, 5])
    best, checks, t0 = (-1.0, None, None), [], time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        data = by_draw[Q.DRAWS[(epoch - 1) % len(Q.DRAWS)]]
        order = rng.permutation(len(data))
        losses = []
        model.train()
        for i in range(0, len(order), Q.BATCH):
            part = [expand(data[j]) for j in order[i:i + Q.BATCH]]
            loss = loss_fn(cfg, model(Q.collate(part)), part)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Q.CLIP)
            opt.step()
            losses.append(float(loss))
        model.eval()
        rec = [x[1] for x in score_list(model, kg, rows["slice"])]
        v = float(pd.DataFrame({"u": [r["u"] for r in rows["slice"]], "rec": rec}).groupby("u").rec.mean().mean())
        checks.append({"epoch": epoch, "loss": float(np.mean(losses)), "slice_recall20": v, "elapsed_s": time.time() - t0})
        print(f"{arm} fold {k} seed {seed} epoch {epoch} loss {np.mean(losses):.4f} slice {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v > best[0]:
            best = (v, epoch, copy.deepcopy(model.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"{arm}_fold{k}_seed{seed}.pt"
    torch.save(best[2], ck)
    (OUT / f"{arm}_fold{k}_seed{seed}.json").write_text(json.dumps({
        "arm": arm, "config": cfg, "fold": k, "seed": seed, "kept_epoch": best[1], "kept_slice_recall20": best[0],
        "checks": checks, "wall_s": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "code_sha256": code_sha(), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}))


def score(arm, seed):
    cfg = config(arm)
    torch.set_num_threads(1)
    kg = Q.D.load()
    out = []
    for k in range(Q.C.FOLDS):
        rows = load_arm_rows(cfg, k, ("test_hard", "test_clean"))
        m = json.loads((OUT / f"{arm}_fold{k}_seed{seed}.json").read_text())
        ck = OUT / f"{arm}_fold{k}_seed{seed}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"]
        assert m["code_sha256"] == code_sha(), "code changed since training"
        model = make_model(cfg, seed)
        model.load_state_dict(torch.load(ck))
        model.eval()
        for name in ("test_hard", "test_clean"):
            for r, (hits, rec) in zip(rows[name], score_list(model, kg, rows[name])):
                out.append(dict(arm=arm, seed=seed, fold=k, condition=r["condition"], path=r["path"], group=r["group"],
                                draw=r["draw"], hits=hits, recall=rec))
        del rows
    pd.DataFrame(out).to_csv(OUT / f"rows_{arm}_seed{seed}.csv", index=False)


# ---------------------------------------------------------------- checks (training queries of fold 0 only)
def checks():
    torch.set_num_threads(2)
    kg = Q.D.load()
    res = {}
    # 1. the width builder at width 64 equals qf2's qf_sum model: weights and output
    rows = Q.load_rows(0)["train"][:8]
    for s in SEEDS:
        a, b = qf2.make_model("qf_sum", s), build_model(64, s)
        same_w = all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())) \
            and list(a.state_dict()) == list(b.state_dict())
        with torch.no_grad():
            same_out = torch.equal(a(Q.collate(rows)), b(Q.collate(rows)))
        res[f"width_builder_seed{s}"] = bool(same_w and same_out)
    # 2. wide lists and compact rows, on 12 fold-0 training queries
    test, sl, tr = Q.fold_parts(kg, 0)
    rng = np.random.default_rng(7)
    ok_pool, ok_nest, ok_expand = [], [], []
    for u in rng.choice(tr, 12, replace=False):
        u = int(u)
        d = int(rng.choice(Q.DRAWS))
        q = Q.D.make_query(kg, u, d, "hard")
        m = kg.masked_membership(u, (0,))
        r = Q.R.retrieve(kg, q.clues, m)
        order = wide_order(kg, r, q.excluded)
        p256, p512 = np.sort(order[:256]), np.sort(order[:512])
        ok_pool.append(bool(np.array_equal(p256, Q.R.wide_pool(kg, r, q.excluded))))
        union = np.setdiff1d(r["pool"], q.excluded)
        ok_nest.append(bool(np.isin(union, p256).all() and np.isin(p256, p512).all()))
        ref = Q.build_row(kg, u, d, "hard", 0)
        meta = dict(u=u, path=int(kg.ids[u]), group=int(kg.groups[u]), fold=int(kg.folds[u]), draw=d, condition="hard")
        ex = expand(compact_row(kg, q, m, r["pool"], meta))
        ok_expand.append(all(np.array_equal(np.asarray(ref[f]), np.asarray(ex[f])) and np.asarray(ref[f]).dtype == np.asarray(ex[f]).dtype
                             for f in ("src", "dst", "rel", "proteins", "pool", "visible", "target"))
                         and all(ref[f] == ex[f] for f in ("n_nodes", "n_prot", "den")))
    res["wide256_equals_team_wide_pool"] = all(ok_pool)
    res["union_in_256_in_512"] = all(ok_nest)
    res["compact_rows_expand_identically"] = all(ok_expand)
    res["n_checked_queries"] = len(ok_pool)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "rows":
        build_wide_rows(int(sys.argv[2]))
    elif cmd == "train":
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "score":
        score(sys.argv[2], int(sys.argv[3]))
    elif cmd == "checks":
        checks()
