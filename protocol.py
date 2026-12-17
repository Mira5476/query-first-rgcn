"""The pathway task's population, folds and query draws, rebuilt from the slides.

Everything here is decided before any model trains and is written to
``out/protocol.json`` and ``out/queries.npz``.  Nothing reads a model output.
"""

from __future__ import annotations
from settings import DATA  # noqa: E402,F401  (paths; puts the team package on sys.path)

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

SUBGRAPH = str(DATA / "pathway_subgraph.csv")
OUT = Path(__file__).parent / "out"

SPLIT_SEED = 42
QUERY_SEED = 4242
CLEAN_SEED = 4343
N_FOLDS = 5
RESERVE_TARGET = 125
SLICE_SHARE = 0.15
JACCARD = 0.5
MIN_SIZE, MAX_SIZE = 10, 100
N_DRAWS = 4


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Graph:
    """Integer-indexed proteins, functions, pathways and their records."""

    def __init__(self, path: str = SUBGRAPH):
        df = pd.read_csv(path)
        pw = df[(df.relation == "pathway_protein") & (df.x_type == "pathway")]
        pw = pw.drop_duplicates(["x_index", "y_index"])
        self.protein_kg = np.sort(pw.y_index.unique())
        self.pathway_kg = np.sort(pw.x_index.unique())
        pid = {int(k): i for i, k in enumerate(self.protein_kg)}
        wid = {int(k): i for i, k in enumerate(self.pathway_kg)}
        self.protein_name = (
            pw.drop_duplicates("y_index").set_index("y_index").loc[self.protein_kg, "y_name"].tolist()
        )
        self.pathway_name = (
            pw.drop_duplicates("x_index").set_index("x_index").loc[self.pathway_kg, "x_name"].tolist()
        )
        self.n_proteins = len(self.protein_kg)
        self.n_pathways = len(self.pathway_kg)

        memb = np.array([[wid[int(a)], pid[int(b)]] for a, b in zip(pw.x_index, pw.y_index)], dtype=np.int64)
        self.memb = memb[np.lexsort((memb[:, 1], memb[:, 0]))]  # (pathway, protein)

        pp = df[df.relation == "protein_protein"][["x_index", "y_index"]]
        pp = pp[pp.x_index.isin(pid) & pp.y_index.isin(pid) & (pp.x_index != pp.y_index)]
        a = pp.x_index.map(pid).to_numpy()
        b = pp.y_index.map(pid).to_numpy()
        pairs = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
        self.ppi = pairs.astype(np.int64)

        mf = df[(df.relation == "molfunc_protein") & (df.x_type == "molecular_function")]
        mf = mf[mf.y_index.isin(pid)].drop_duplicates(["x_index", "y_index"])
        self.function_kg = np.sort(mf.x_index.unique())
        fid = {int(k): i for i, k in enumerate(self.function_kg)}
        func = np.array([[pid[int(p)], fid[int(f)]] for f, p in zip(mf.x_index, mf.y_index)], dtype=np.int64)
        self.func = func[np.lexsort((func[:, 1], func[:, 0]))]  # (protein, function)
        self.n_functions = len(self.function_kg)

        self.members = [np.sort(self.memb[self.memb[:, 0] == w, 1]) for w in range(self.n_pathways)]
        self.sizes = np.array([len(m) for m in self.members])
        self.degree = np.bincount(self.ppi.ravel(), minlength=self.n_proteins)
        self.fcount = np.bincount(self.func[:, 0], minlength=self.n_proteins)
        self.n_memberships = np.bincount(self.memb[:, 1], minlength=self.n_proteins)

    def jaccard(self) -> np.ndarray:
        m = sparse.csr_matrix(
            (np.ones(len(self.memb)), (self.memb[:, 0], self.memb[:, 1])),
            shape=(self.n_pathways, self.n_proteins),
        )
        inter = (m @ m.T).toarray()
        union = self.sizes[:, None] + self.sizes[None, :] - inter
        return inter / np.maximum(union, 1)


def degree_bin(deg: np.ndarray) -> np.ndarray:
    return np.floor(np.log2(deg + 1)).astype(int)


def function_bin(fc: np.ndarray) -> np.ndarray:
    return np.digitize(fc, [1, 2, 3, 5, 9])


class DecoySampler:
    """A non-member matched to a template member on degree and function bins.

    Widening, only when nothing matches: degree bin +/-1, then any function
    bin, then any non-member.
    """

    def __init__(self, g: Graph):
        self.g = g
        self.dbin = degree_bin(g.degree)
        self.fbin = function_bin(g.fcount)
        self.by_bins: dict[tuple[int, int], np.ndarray] = {}
        for p in range(g.n_proteins):
            self.by_bins.setdefault((int(self.dbin[p]), int(self.fbin[p])), []).append(p)
        self.by_bins = {k: np.array(v) for k, v in self.by_bins.items()}
        self.widened = 0

    def _pool(self, template: int, level: int) -> np.ndarray:
        d, f = int(self.dbin[template]), int(self.fbin[template])
        if level == 0:
            keys = [(d, f)]
        elif level == 1:
            keys = [(d + s, f) for s in (-1, 0, 1)]
        elif level == 2:
            keys = [k for k in self.by_bins if abs(k[0] - d) <= 1]
        else:
            return np.arange(self.g.n_proteins)
        parts = [self.by_bins[k] for k in keys if k in self.by_bins]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=int)

    def draw(self, rng: np.random.Generator, template: int, members: np.ndarray) -> int:
        for level in range(4):
            pool = self._pool(template, level)
            pool = pool[~np.isin(pool, members)]
            if len(pool):
                if level:
                    self.widened += 1
                return int(rng.choice(pool))
        raise RuntimeError("no decoy available")


def corrupted_query(rng, members, sampler):
    """Four members and one matched decoy; the decoy is last."""
    q = rng.choice(members, 4, replace=False)
    template = int(rng.choice(q))
    decoy = sampler.draw(rng, template, members)
    return np.concatenate([np.sort(q), [decoy]]).astype(np.int64)


def build() -> dict:
    g = Graph()
    J = g.jaccard()
    targets = np.flatnonzero((g.sizes >= MIN_SIZE) & (g.sizes <= MAX_SIZE))
    tj = J[np.ix_(targets, targets)] >= JACCARD
    n_groups, labels = connected_components(sparse.csr_matrix(tj), directed=False)
    groups = [targets[labels == c].tolist() for c in range(n_groups)]

    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n_groups)
    reserve, taken = [], 0
    for c in order:
        if taken >= RESERVE_TARGET:
            break
        reserve.append(int(c))
        taken += len(groups[c])
    rest = [int(c) for c in order if int(c) not in set(reserve)]

    rng = np.random.default_rng([SPLIT_SEED, 1])
    rest = [rest[i] for i in rng.permutation(len(rest))]
    rest.sort(key=lambda c: -len(groups[c]))  # stable: ties keep the shuffled order
    fold_groups = [[] for _ in range(N_FOLDS)]
    fold_sizes = [0] * N_FOLDS
    for c in rest:
        k = int(np.argmin(fold_sizes))
        fold_groups[k].append(c)
        fold_sizes[k] += len(groups[c])

    slices = []
    for k in range(N_FOLDS):
        train_groups = [c for j in range(N_FOLDS) if j != k for c in fold_groups[j]]
        n_train = sum(len(groups[c]) for c in train_groups)
        rng = np.random.default_rng([SPLIT_SEED, 2, k])
        chosen, count = [], 0
        for i in rng.permutation(len(train_groups)):
            if count >= SLICE_SHARE * n_train:
                break
            chosen.append(train_groups[i])
            count += len(groups[train_groups[i]])
        slices.append(sorted(chosen))

    partners = {int(t): np.flatnonzero(J[t] >= JACCARD).tolist() for t in targets}
    reserve_targets = sorted(p for c in reserve for p in groups[c])

    folds = []
    for k in range(N_FOLDS):
        test = sorted(p for c in fold_groups[k] for p in groups[c])
        sl = sorted(p for c in slices[k] for p in groups[c])
        train = sorted(
            p for j in range(N_FOLDS) if j != k for c in fold_groups[j] for p in groups[c] if p not in set(sl)
        )
        removed = sorted({q for t in test + sl + reserve_targets for q in partners[t]})
        folds.append(
            {"fold": k, "test": test, "slice": sl, "train": train, "removed_pathways": removed}
        )

    sampler = DecoySampler(g)
    queries = np.zeros((g.n_pathways, N_DRAWS, 5), dtype=np.int64) - 1
    clean = np.zeros((g.n_pathways, N_DRAWS, 5), dtype=np.int64) - 1
    for t in targets:
        for d in range(N_DRAWS):
            queries[t, d] = corrupted_query(np.random.default_rng([QUERY_SEED, int(t), d]), g.members[t], sampler)
            clean[t, d] = np.sort(np.random.default_rng([CLEAN_SEED, int(t), d]).choice(g.members[t], 5, replace=False))

    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "queries.npz", corrupted=queries, clean=clean)
    record = {
        "subgraph_sha256": sha256(SUBGRAPH),
        "counts": {
            "proteins": g.n_proteins,
            "functions": g.n_functions,
            "pathways": g.n_pathways,
            "ppi_pairs": len(g.ppi),
            "protein_function_links": len(g.func),
            "memberships": len(g.memb),
            "targets": len(targets),
            "groups": n_groups,
            "reserve_targets": len(reserve_targets),
            "scored_targets": sum(len(f["test"]) for f in folds),
            "decoys_widened": sampler.widened,
        },
        "seeds": {"split": SPLIT_SEED, "query": QUERY_SEED, "clean": CLEAN_SEED},
        "groups": groups,
        "reserve_groups": sorted(reserve),
        "reserve_targets": reserve_targets,
        "folds": folds,
        "partners": partners,
    }
    (OUT / "protocol.json").write_text(json.dumps(record))
    record["queries_sha256"] = sha256(OUT / "queries.npz")
    (OUT / "protocol.json").write_text(json.dumps(record))
    return record


if __name__ == "__main__":
    r = build()
    print(json.dumps(r["counts"], indent=1))
    for f in r["folds"]:
        print(f["fold"], "test", len(f["test"]), "slice", len(f["slice"]), "train", len(f["train"]),
              "removed pathways", len(f["removed_pathways"]))
    print("protocol sha256", sha256(OUT / "protocol.json"))
    sys.exit(0)
