#!/usr/bin/env python3
"""Phase 3a (PHASE3A_PLAN.md): rule score + learned correction on the ~115, 256 and 512 lists.

Every path is relative to this file's folder (pathway_task/). Finished work is skipped on rerun, and a run
interrupted mid-way resumes from its last finished epoch.

    python phase3a.py all      build rows, train, score and report everything still missing
    python phase3a.py rows     [--folds 0 1 2 3 4]
    python phase3a.py train    --arm res512 --fold 0 --seed 11
    python phase3a.py score    --arm res512 --seed 11
    python phase3a.py report
    python phase3a.py smoke    CPU test on a few training-fold queries (no held-out query is read)

Options: --device (default: cuda if available, else cpu), --team-root (default probe/, or $PATHWAY_TEAM_ROOT),
         --rows-dir (default out/phase3a/rows), --out (default out/phase3a), --arms, --threads.
"""
from __future__ import annotations

import argparse, copy, gzip, hashlib, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
TEAM_SHA = {
    "pathway_completion/config.py": "0b008918c69a68883ffa287a2691bea52f7a36c485edf78236e4afded0bf5ae4",
    "pathway_completion/data.py": "b5e7570c5e72f678646541ab61837232ef4accbfc8737ae6bf64be036e0e2f1e",
    "pathway_completion/retrieval.py": "68ab86ee3ad913e46544600cfbe1595209e2652d18fd5a372895c66b758348c1",
    "data/edges.npz": "545b43df21cc8c335f5508a9896ef5f3bb2d7abc45f559032da364813afd2906",
}
REFERENCE = ROOT / "out" / "parity" / "arm_a_rows.csv"   # qf_sum_40 + rules through the team's combiner (44.76% hard)
HASHES = ROOT / "data" / "phase3a_row_hashes.json.gz"    # rows cached in the cloud workspace (Phase 1)
DRAWS, SEEDS = (20, 21, 22, 23), (11, 17, 31)
N_REL, N_CLUES, DIM, LAYERS, BATCH, LR, WD, CLIP, EPOCHS, TOP_K = 6, 5, 64, 6, 32, 1e-3, 1e-4, 1.0, 80, 20
SLICE_SHARE = 0.15
LISTS = {"res115": 115, "res256": 256, "res512": 512}   # 115 = the team's union list (75 to 128 long)
KEY = ["fold", "condition", "path", "group", "draw"]
C = D = R = None   # the team's config, data and retrieval modules


def code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_team(root):
    global C, D, R
    root = Path(root).resolve()
    for rel, sha in TEAM_SHA.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if got != sha:
            sys.exit(f"{root / rel}: SHA-256 {got[:12]} is not the team's {sha[:12]}")
    (root / "pathway_completion" / "__init__.py").touch(exist_ok=True)
    sys.path.insert(0, str(root))
    from pathway_completion import config, data, retrieval
    C, D, R = config, data, retrieval
    assert C.N_CLUES == N_CLUES and C.TOP_K == TOP_K
    return D.load()


def pick_device(name):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_atomic(obj, path, kind="torch"):
    tmp = path.with_name(path.name + ".tmp")
    if kind == "torch":
        torch.save(obj, tmp)
    elif kind == "pickle":
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
    else:
        tmp.write_text(obj)
    os.replace(tmp, path)


# ============================================================ rows
def fold_parts(kg, k):
    """qf.fold_parts: held-out fold, inner slice (15% of the training overlap groups) and training pathways."""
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


def wide_order(kg, r, excluded):
    """retrieval.wide_pool's ordering, uncut: better of vote and walk rank, ties by vote rank."""
    eligible = np.setdiff1d(np.arange(len(kg.cand)), excluded)
    key = r["best"][eligible].astype(np.int64) * (2 * len(kg.cand)) + r["by_vote"][eligible]
    return eligible[np.argsort(key, kind="stable")]


def make_row(kg, q, m, r, pool, meta):
    """The team's local query graph (qf.build_row) for a list, compact (int32 triples), with the rule score."""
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
        np.array([[0, 1 + i, 0] for i in range(N_CLUES)])]).astype(np.int64)
    visible = ~np.isin(pool, q.excluded)
    rrf = r["rrf"][pool].astype(np.float64)
    mu, sd = rrf[visible].mean(), rrf[visible].std()
    z = (rrf - mu) / sd if sd > 0 else rrf - mu
    return dict(meta, n_nodes=n + 1 + len(terms) + len(pathways), n_prot=n, triples=triples.astype(np.int32),
                pool=pool.astype(np.int32), visible=visible, target=np.isin(pool, q.truth) & visible,
                den=int(q.hidden), rule_z=z.astype(np.float32))


def row_hash(triples, pool, visible, target, n_nodes):
    h = hashlib.sha256()
    for a in (np.asarray(triples, np.int32), np.asarray(pool, np.int32), np.asarray(visible, np.uint8),
              np.asarray(target, np.uint8), np.array([n_nodes], np.int64)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def hash_key(L, k, path, draw, condition):
    return f"{L}|{k}|{path}|{draw}|{condition}"


def rows_files(rows_dir, L, k):
    return rows_dir / f"L{L}_fold{k}_fit.pkl", rows_dir / f"L{L}_fold{k}_test.pkl"


def build_rows(kg, k, rows_dir, out, smoke=False):
    done = rows_dir / f"fold{k}.done.json"
    if done.exists():
        return
    test, sl, tr = fold_parts(kg, k)
    plan = [("train", tr, "hard"), ("slice", sl, "hard"), ("test_hard", test, "hard"), ("test_clean", test, "clean")]
    if smoke:   # training-fold pathways only; the "test" parts reuse slice pathways
        plan = [("train", tr[:4], "hard"), ("slice", sl[:3], "hard"), ("test_hard", sl[:3], "hard"), ("test_clean", sl[:3], "clean")]
    expected = json.loads(gzip.open(HASHES, "rt").read()) if HASHES.exists() else {}
    t0 = time.time()
    rows = {L: {p: [] for p, _, _ in plan} for L in LISTS.values()}
    cover, check = [], {L: {"rows": 0, "matched": 0, "differ": 0, "not_in_reference": 0} for L in LISTS.values()}
    for name, us, cond in plan:
        for u in us:
            m = kg.masked_membership(u, (k,))
            for d in DRAWS:
                q = D.make_query(kg, u, d, "clean" if cond == "clean" else "hard")
                r = R.retrieve(kg, q.clues, m)
                union, order = r["pool"], wide_order(kg, r, q.excluded)
                k_q = int((~np.isin(union, q.excluded)).sum())
                meta = dict(u=u, path=int(kg.ids[u]), group=int(kg.groups[u]), fold=k, draw=d, condition=cond, k_q=k_q)
                rec = dict(part=name, fold=k, condition=cond, path=meta["path"], group=meta["group"], draw=d,
                           hidden=int(q.hidden), k_q=k_q)
                for L in LISTS.values():
                    row = make_row(kg, q, m, r, union if L == 115 else np.sort(order[:L]), meta)
                    rows[L][name].append(row)
                    rec[f"listed_{L}"] = int(row["target"].sum())
                    want = expected.get(hash_key(L, k, meta["path"], d, cond))
                    got = row_hash(row["triples"], row["pool"], row["visible"], row["target"], row["n_nodes"])
                    c = check[L]
                    c["rows"] += 1
                    c["not_in_reference" if want is None else "matched" if want == got else "differ"] += 1
                cover.append(rec)
        print(f"rows fold {k}: {name} done ({time.time() - t0:.0f}s)", flush=True)
    rows_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for L in LISTS.values():
        fit, tst = rows_files(rows_dir, L, k)
        save_atomic({p: rows[L][p] for p in ("train", "slice")}, fit, "pickle")
        save_atomic({p: rows[L][p] for p in ("test_hard", "test_clean")}, tst, "pickle")
    pd.DataFrame(cover).to_csv(out / f"coverage_fold{k}.csv", index=False)
    info = {"fold": k, "seconds": round(time.time() - t0), "hash_check": check, "code_sha256": code_sha(), "smoke": smoke}
    (out / f"rows_fold{k}.json").write_text(json.dumps(info, indent=1))
    bad = {L: c for L, c in check.items() if c["differ"] > 0.001 * c["rows"]}
    print(f"rows fold {k}: hash check {json.dumps(check)}", flush=True)
    if bad and not smoke:
        sys.exit(f"fold {k}: rows differ from the cached rows beyond 0.1%: {bad}; not continuing")
    save_atomic(json.dumps(info), done, "text")


def load_rows(rows_dir, L, k, part):
    fit, tst = rows_files(rows_dir, L, k)
    with open(fit if part == "fit" else tst, "rb") as f:
        return pickle.load(f)


# ============================================================ model
class Layer(nn.Module):
    """EvidenceDrop's R-GCN layer (model.RGCNLayer's parameters) with summed messages (qf2.SumRGCNLayer)."""

    def __init__(self, d):
        super().__init__()
        self.self_weight = nn.Linear(d, d, bias=False)
        self.rel_weight = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(N_REL)])

    def forward(self, h, edges, n):
        out = self.self_weight(h)
        for rid, (src, dst) in edges.items():
            summed = torch.zeros((n, h.shape[1]), dtype=h.dtype, device=h.device).index_add(0, dst, h.index_select(0, src))
            out = out + self.rel_weight[rid](summed)
        return out


class Residual(nn.Module):
    """qf_sum's network as a correction to the rule score: score = rule_z + head(h)."""

    def __init__(self, d=DIM):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d) * 0.1)
        self.layers = nn.ModuleList([Layer(d) for _ in range(LAYERS)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(LAYERS)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.self_weight.weight)
            for w in layer.rel_weight:
                nn.init.xavier_uniform_(w.weight)

    def correction(self, b):
        n = b["n_nodes"]
        boundary = torch.zeros(n, self.query.shape[0], device=self.query.device)
        boundary[b["query_nodes"]] = self.query
        h = boundary.clone()
        for layer, norm in zip(self.layers, self.norms):
            h = h + F.relu(norm(layer(h, b["edges"], n) + boundary))
        return self.head(h[b["cand_nodes"]]).squeeze(-1)

    def forward(self, b):
        return b["rule_z"] + self.correction(b)


def make_model(seed, zero_last=True):
    """qf2.make_model("qf_sum", seed)'s weights (same construction order), last head layer then set to zero."""
    torch.manual_seed(seed)
    model = Residual()
    if zero_last:
        nn.init.zeros_(model.head[2].weight)
        nn.init.zeros_(model.head[2].bias)
    return model


def collate(rows, dev):
    """Disjoint union of query graphs (qf.collate), on the device."""
    offset, src, dst, rel, qn, cn, rz = 0, [], [], [], [], [], []
    for r in rows:
        t = r["triples"].astype(np.int64)
        src.append(np.r_[t[:, 0], t[:, 1]] + offset)
        dst.append(np.r_[t[:, 1], t[:, 0]] + offset)
        rel.append(np.r_[t[:, 2], t[:, 2] + 3])
        qn.append(offset)
        cn.append(offset + 1 + N_CLUES + np.arange(len(r["pool"])))
        if "rule_z" in r:
            rz.append(r["rule_z"])
        offset += r["n_nodes"]
    src, dst, rel = np.concatenate(src), np.concatenate(dst), np.concatenate(rel)
    edges = {k: (torch.as_tensor(src[rel == k]).to(dev), torch.as_tensor(dst[rel == k]).to(dev))
             for k in range(N_REL) if (rel == k).any()}
    return dict(n_nodes=offset, edges=edges, query_nodes=torch.as_tensor(qn).to(dev),
                cand_nodes=torch.as_tensor(np.concatenate(cn)).to(dev),
                rule_z=torch.as_tensor(np.concatenate(rz)).to(dev) if rz else None)


def pairwise_loss(scores, rows):
    """qf.pairwise_loss: softplus(negative - positive) over each query's visible candidates, mean over queries."""
    losses, start = [], 0
    for r in rows:
        s = scores[start:start + len(r["pool"])]
        start += len(r["pool"])
        pos = torch.as_tensor(r["target"], device=s.device)
        neg = torch.as_tensor(r["visible"] & ~r["target"], device=s.device)
        if pos.any() and neg.any():
            losses.append(F.softplus(s[neg][None, :] - s[pos][:, None]).mean())
    return torch.stack(losses).mean() if losses else None


@torch.no_grad()
def model_scores(model, rows, dev, chunk=64):
    out = []
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        s = model(collate(part, dev)).double().cpu().numpy()
        start = 0
        for r in part:
            out.append(s[start:start + len(r["pool"])])
            start += len(r["pool"])
    return out


def top_hits(kg, r, s, ks):
    """Hidden members among the top k visible candidates, ties by the team's key (qf.team_recall's ordering)."""
    vis = np.flatnonzero(r["visible"])
    order = np.lexsort((kg.tie[r["pool"][vis]], -np.asarray(s, dtype=np.float64)[vis]))
    tgt = r["target"][vis][order]
    return [int(tgt[:k].sum()) for k in ks]


def slice_recall(kg, model, rows, dev):
    rec = [top_hits(kg, r, s, [TOP_K])[0] / r["den"] for r, s in zip(rows, model_scores(model, rows, dev))]
    return float(pd.DataFrame({"u": [r["u"] for r in rows], "rec": rec}).groupby("u").rec.mean().mean())


# ============================================================ training and scoring
def run_name(arm, k, seed):
    return f"{arm}_fold{k}_seed{seed}"


def train_run(kg, arm, k, seed, fit, dev, out, epochs=EPOCHS):
    name = run_name(arm, k, seed)
    man, ck, st = out / f"{name}.json", out / f"{name}.pt", out / f"{name}.state.pt"
    if man.exists():
        print(f"{name}: finished earlier, skipped", flush=True)
        return
    by_draw = {d: [r for r in fit["train"] if r["draw"] == d] for d in DRAWS}
    model = make_model(seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    rng = np.random.default_rng([seed, k, 5])
    if st.exists():
        s = torch.load(st, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        rng.bit_generator.state = s["rng"]
        start, best, checks, spent = s["epoch"] + 1, s["best"], s["checks"], s["seconds"]
        print(f"{name}: resuming after epoch {s['epoch']}", flush=True)
    else:
        model.eval()
        v0 = slice_recall(kg, model, fit["slice"], dev)  # the rules alone (correction exactly zero)
        start, best, checks, spent = 1, (-1.0, None, None), [{"epoch": 0, "slice_recall20": v0}], 0.0
    t0 = time.time()
    for epoch in range(start, epochs + 1):
        data = by_draw[DRAWS[(epoch - 1) % len(DRAWS)]]
        order = rng.permutation(len(data))
        losses = []
        model.train()
        for i in range(0, len(order), BATCH):
            part = [data[j] for j in order[i:i + BATCH]]
            loss = pairwise_loss(model(collate(part, dev)), part)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            losses.append(float(loss))
        model.eval()
        v = slice_recall(kg, model, fit["slice"], dev)
        checks.append({"epoch": epoch, "loss": float(np.mean(losses)), "slice_recall20": v})
        if v > best[0]:
            best = (v, epoch, {k_: t.detach().cpu().clone() for k_, t in model.state_dict().items()})
        elapsed = spent + time.time() - t0
        print(f"{name} epoch {epoch} loss {np.mean(losses):.4f} slice {v:.4f} (rules {checks[0]['slice_recall20']:.4f}; {elapsed:.0f}s)", flush=True)
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state, epoch=epoch,
                         best=best, checks=checks, seconds=elapsed), st)
    save_atomic(best[2], ck)
    save_atomic(json.dumps({
        "arm": arm, "list": LISTS[arm], "fold": k, "seed": seed, "epochs": epochs, "kept_epoch": best[1],
        "kept_slice_recall20": best[0], "rules_slice_recall20": checks[0]["slice_recall20"], "checks": checks,
        "seconds": spent + time.time() - t0, "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__,
        "code_sha256": code_sha(), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}, indent=1), man, "text")
    st.unlink(missing_ok=True)


def score_run(kg, arm, seed, dev, out, rows_dir, folds=range(5)):
    dest = out / f"rows_{arm}_seed{seed}.csv"
    if dest.exists():
        print(f"{dest.name}: scored earlier, skipped", flush=True)
        return
    recs = []
    for k in folds:
        m = json.loads((out / f"{run_name(arm, k, seed)}.json").read_text())
        ck = out / f"{run_name(arm, k, seed)}.pt"
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["checkpoint_sha256"], f"{ck.name}: checksum"
        assert m["code_sha256"] == code_sha(), f"{ck.name}: phase3a.py changed since training"
        model = make_model(seed).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev))
        model.eval()
        tst = load_rows(rows_dir, LISTS[arm], k, "test")
        for part in ("test_hard", "test_clean"):
            rows = tst[part]
            for r, s in zip(rows, model_scores(model, rows, dev)):
                ks = [TOP_K, r["k_q"], 115, 256]
                h = top_hits(kg, r, s, ks)
                rh = top_hits(kg, r, r["rule_z"], [TOP_K])[0]
                recs.append(dict(arm=arm, seed=seed, fold=k, condition=r["condition"], path=r["path"], group=r["group"],
                                 draw=r["draw"], den=r["den"], listed=int(r["target"].sum()), k_q=r["k_q"],
                                 hits=h[0], recall=h[0] / r["den"], rules_hits=rh, rules_recall=rh / r["den"],
                                 top_kq=h[1], top115=h[2], top256=h[3]))
        print(f"scored {arm} seed {seed} fold {k}", flush=True)
    save_atomic(pd.DataFrame(recs).to_csv(index=False), dest, "text")


# ============================================================ report
def interval(values, groups, resamples=5000, seed=20261119):
    """The team's group bootstrap (as in overlap.interval): 5,000 resamples of overlap groups."""
    v, g = np.asarray(values), np.asarray(groups)
    unique = np.unique(g)
    sums = np.array([v[g == x].sum() for x in unique])
    counts = np.array([(g == x).sum() for x in unique])
    ix = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    est = sums[ix].sum(1) / counts[ix].sum(1)
    q = np.quantile(est, [0.01, 0.025, 0.975, 0.99])
    return {"estimate": 100 * float(v.mean()), "ci95": [100 * float(q[1]), 100 * float(q[2])],
            "ci98_nominal": [100 * float(q[0]), 100 * float(q[3])]}


def ratio_interval(num, den, groups, resamples=5000, seed=20261119):
    """The same resampling for a ratio of sums (e.g. mean recall / mean ceiling)."""
    n, d, g = np.asarray(num, float), np.asarray(den, float), np.asarray(groups)
    unique = np.unique(g)
    ns = np.array([n[g == x].sum() for x in unique])
    ds = np.array([d[g == x].sum() for x in unique])
    ix = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    est = ns[ix].sum(1) / ds[ix].sum(1)
    q = np.quantile(est, [0.025, 0.975])
    return {"estimate": 100 * float(n.sum() / d.sum()), "ci95": [100 * float(q[0]), 100 * float(q[1])]}


def per_query(df, cols):
    return df.groupby(KEY)[cols].mean().reset_index()


def report(out, arms, reference=REFERENCE, n_queries=2984):
    res = {"reference": str(reference.relative_to(ROOT)) if reference.is_relative_to(ROOT) else str(reference)}
    cfiles = [out / f"coverage_fold{k}.csv" for k in range(5) if (out / f"coverage_fold{k}.csv").exists()]
    if not cfiles:
        sys.exit(f"no rows built yet in {out}")
    cov = pd.concat([pd.read_csv(f) for f in cfiles])
    cov = cov[cov.part.isin(["test_hard", "test_clean"])]
    ref = per_query(pd.read_csv(reference), ["recall"]) if reference.exists() else None
    res["arms"], res["lists"], tables = {}, {}, {}
    for arm in arms:
        files = [out / f"rows_{arm}_seed{s}.csv" for s in SEEDS]
        if not all(f.exists() for f in files):
            continue
        df = pd.concat([pd.read_csv(f) for f in files])
        cnt = df.groupby(["seed", "condition"]).size()
        assert (cnt == n_queries).all(), cnt.to_dict()
        a = per_query(df, ["recall", "rules_recall", "top_kq", "top115", "top256", "den", "listed", "k_q"])
        man = [json.loads((out / f"{run_name(arm, int(k), s)}.json").read_text()) for k in sorted(df.fold.unique()) for s in SEEDS]
        assert len({m["code_sha256"] for m in man}) == 1, "runs carry different code hashes"
        r_ = {"kept_epochs": [{"fold": m["fold"], "seed": m["seed"], "kept_epoch": m["kept_epoch"], "of": m["epochs"],
                               "slice_kept": round(100 * m["kept_slice_recall20"], 2),
                               "slice_rules_epoch0": round(100 * m["rules_slice_recall20"], 2),
                               "minutes": round(m["seconds"] / 60, 1), "device": m["gpu"] or m["device"]} for m in man],
              "code_sha256": man[0]["code_sha256"], "levels": {}, "vs_reference": {}}
        L = LISTS[arm]
        for cond in ("hard", "clean"):
            c = a[a.condition == cond]
            r_["levels"][cond] = {"residual": interval(c.recall, c.group), "rules_alone": interval(c.rules_recall, c.group)}
            if ref is not None:
                w = ref.merge(c, on=KEY, suffixes=("_ref", ""), validate="one_to_one")
                assert len(w) == len(c) == n_queries
                r_["levels"][cond]["reference"] = interval(w.recall_ref, w.group)
                r_["vs_reference"][cond] = interval(w.recall - w.recall_ref, w.group)
            ceil = np.minimum(TOP_K, c.listed) / c.den
            r_["levels"][cond].update(
                coverage=100 * float((c.listed / c.den).mean()), ceiling=100 * float(ceil.mean()),
                residual_share_of_ceiling=ratio_interval(c.recall, ceil, c.group),
                rules_share_of_ceiling=ratio_interval(c.rules_recall, ceil, c.group))
        if L == 512:   # cascade check: the model's top K of the 512 list against the rules' own lists
            cv = cov.drop(columns=["k_q"]).merge(a, on=KEY, validate="one_to_one")
            r_["cascade"] = {}
            for cond, c in cv.groupby("condition"):
                r_["cascade"][cond] = {
                    "rules_115_list": 100 * float((c.listed_115 / c.hidden).mean()),
                    "rules_256_list": 100 * float((c.listed_256 / c.hidden).mean()),
                    "model_top_kq": interval(c.top_kq / c.hidden, c.group),
                    "model_top_115": interval(c.top115 / c.hidden, c.group),
                    "model_top_256": interval(c.top256 / c.hidden, c.group),
                    "top_kq_minus_rules_115": interval((c.top_kq - c.listed_115) / c.hidden, c.group),
                    "top_115_minus_rules_115": interval((c.top115 - c.listed_115) / c.hidden, c.group),
                    "top_256_minus_rules_256": interval((c.top256 - c.listed_256) / c.hidden, c.group),
                    "mean_k_q": float(c.k_q.mean())}
        if arm == "res512" and "hard" in r_["vs_reference"]:
            h, cl = r_["vs_reference"]["hard"], r_["vs_reference"]["clean"]
            r_["verdict"] = {"rule": "pass if res512 - reference (hard) >= +0.5 with 95% lower end > 0, and the clean "
                                     "difference's 95% upper end >= 0",
                             "hard_passes": bool(h["estimate"] >= 0.5 and h["ci95"][0] > 0),
                             "clean_safeguard_holds": bool(cl["ci95"][1] >= 0)}
            r_["verdict"]["passes"] = r_["verdict"]["hard_passes"] and r_["verdict"]["clean_safeguard_holds"]
            r_["verdict"]["next"] = "Phase 3b (whole-graph scoring)" if r_["verdict"]["passes"] else "stop and report"
        res["arms"][arm] = r_
    for cond, c in cov.groupby("condition"):
        res["lists"][cond] = {str(L): {"coverage": 100 * float((c[f"listed_{L}"] / c.hidden).mean()),
                                       "ceiling": 100 * float((np.minimum(TOP_K, c[f"listed_{L}"]) / c.hidden).mean())}
                              for L in LISTS.values()}
    (out / "report.json").write_text(json.dumps(res, indent=1))
    f = lambda d: f"{d['estimate']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
    for arm, r_ in res["arms"].items():
        lv = r_["levels"]
        print(f"\n{arm}: residual hard {lv['hard']['residual']['estimate']:.2f}, clean {lv['clean']['residual']['estimate']:.2f}; "
              f"rules alone hard {lv['hard']['rules_alone']['estimate']:.2f}")
        for cond in r_["vs_reference"]:
            print(f"  minus reference ({cond}): {f(r_['vs_reference'][cond])}")
        print(f"  hard: coverage {lv['hard']['coverage']:.2f}, ceiling {lv['hard']['ceiling']:.2f}, "
              f"share of ceiling {lv['hard']['residual_share_of_ceiling']['estimate']:.1f}%")
        if "verdict" in r_:
            print("  VERDICT:", json.dumps(r_["verdict"]))
        if "cascade" in r_ and "hard" in r_["cascade"]:
            cc = r_["cascade"]["hard"]
            print(f"  cascade (hard): model top K_q {cc['model_top_kq']['estimate']:.2f} vs rules ~115 {cc['rules_115_list']:.2f}; "
                  f"top 256 {cc['model_top_256']['estimate']:.2f} vs rules 256 {cc['rules_256_list']:.2f}")
    print(f"\nreport: {out / 'report.json'}")
    return res


# ============================================================ smoke test (CPU, a few steps, no held-out query)
def smoke(args):
    kg = load_team(args.team_root)
    dev = pick_device(args.device or "cpu")
    out = ROOT / "out" / "phase3a_smoke"
    rows_dir = out / "rows"
    build_rows(kg, 0, rows_dir, out, smoke=True)
    info = json.loads((out / "rows_fold0.json").read_text())["hash_check"]
    res = {"hash_check": info}
    fit = load_rows(rows_dir, 512, 0, "fit")
    model = make_model(11).to(dev).eval()
    with torch.no_grad():   # the correction starts at exactly zero, so the scores are the rule scores
        b = collate(fit["slice"][:8], dev)
        res["epoch0_scores_equal_rule_z"] = bool(torch.equal(model(b), b["rule_z"]))
    r0 = fit["slice"][0]   # the rule score is the rrf of retrieve(), standardised over the visible list
    q = D.make_query(kg, r0["u"], r0["draw"], "hard")
    rr = R.retrieve(kg, q.clues, kg.masked_membership(r0["u"], (0,)))
    x = rr["rrf"][r0["pool"]]
    res["rule_z_matches_rrf"] = bool(np.allclose(r0["rule_z"], (x - x[r0["visible"]].mean()) / x[r0["visible"]].std(), atol=1e-6))
    try:   # only where the earlier code is present (not needed on Colab)
        sys.path.insert(0, str(ROOT))
        import qf as Q
        import qf2
        res["fold_parts_equal_qf"] = all(fold_parts(kg, k) == Q.fold_parts(kg, k) for k in range(5))
        rows = Q.load_rows(0)["train"][:8]
        same = []
        for s in SEEDS:
            a, m = qf2.make_model("qf_sum", s), make_model(s, zero_last=False)
            sw = list(a.state_dict()) == list(m.state_dict()) and all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), m.state_dict().values()))
            with torch.no_grad():
                so = torch.equal(a(Q.collate(rows)), m.correction(collate([compact_from_qf(r) for r in rows], torch.device("cpu"))))
            same.append(sw and so)
        res["init_and_outputs_equal_qf_sum"] = all(same)
        from overlap import interval as ov
        ref = per_query(pd.read_csv(REFERENCE), ["recall"])
        res["interval_equals_overlap"] = ov(ref.recall, ref.group) == interval(ref.recall, ref.group)
    except ImportError as e:
        res["earlier_code_checks"] = f"skipped ({e})"
    for arm in ("res512", "res115"):
        fit = load_rows(rows_dir, LISTS[arm], 0, "fit")
        train_run(kg, arm, 0, 11, fit, dev, out, epochs=args.epochs)
        for s in SEEDS[1:]:   # the scorer needs all three seeds: copy the seed-11 run under the other seeds' names
            src = json.loads((out / f"{run_name(arm, 0, 11)}.json").read_text())
            (out / f"{run_name(arm, 0, s)}.pt").write_bytes((out / f"{run_name(arm, 0, 11)}.pt").read_bytes())
            (out / f"{run_name(arm, 0, s)}.json").write_text(json.dumps(dict(src, seed=s)))
        for s in SEEDS:
            score_run(kg, arm, s, dev, out, rows_dir, folds=[0])
    n = len(load_rows(rows_dir, 512, 0, "test")["test_hard"])
    rep = report(out, ("res512", "res115"), reference=out / "no_reference.csv", n_queries=n)
    res["report_ran"] = sorted(rep["arms"])
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def compact_from_qf(r):
    """A qf row (src/dst/rel) as triples, for the equality check."""
    e = len(r["src"]) // 2
    return dict(r, triples=np.stack([r["src"][:e], r["dst"][:e], r["rel"][:e].astype(np.int64)], 1).astype(np.int32))


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "rows", "train", "score", "report", "smoke"])
    ap.add_argument("--device", default=None, help="cuda, cpu or mps (default: cuda if available, else cpu)")
    ap.add_argument("--team-root", default=os.environ.get("PATHWAY_TEAM_ROOT", str(ROOT / "probe")))
    ap.add_argument("--rows-dir", default=str(ROOT / "out" / "phase3a" / "rows"))
    ap.add_argument("--out", default=str(ROOT / "out" / "phase3a"))
    ap.add_argument("--arms", nargs="+", default=["res512", "res256", "res115"], choices=list(LISTS))
    ap.add_argument("--arm", choices=list(LISTS))
    ap.add_argument("--fold", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2, help=argparse.SUPPRESS)  # smoke test only
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.cmd == "smoke":
        return smoke(a)
    out, rows_dir = Path(a.out), Path(a.rows_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "report":
        return report(out, a.arms)
    kg = load_team(a.team_root)
    dev = pick_device(a.device)
    print(f"device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "") + f"; code {code_sha()[:12]}", flush=True)
    if a.cmd in ("rows", "all"):
        for k in a.folds:
            build_rows(kg, k, rows_dir, out)
    if a.cmd == "train":
        train_run(kg, a.arm, a.fold, a.seed, load_rows(rows_dir, LISTS[a.arm], a.fold, "fit"), dev, out)
    if a.cmd == "score":
        score_run(kg, a.arm, a.seed, dev, out, rows_dir)
    if a.cmd == "all":
        for arm in a.arms:   # one run at a time
            for k in range(5):
                if all((out / f"{run_name(arm, k, s)}.json").exists() for s in SEEDS):
                    continue
                fit = load_rows(rows_dir, LISTS[arm], k, "fit")
                for s in SEEDS:
                    train_run(kg, arm, k, s, fit, dev, out)
                del fit
            for s in SEEDS:
                score_run(kg, arm, s, dev, out, rows_dir)
        report(out, a.arms)


if __name__ == "__main__":
    main()
