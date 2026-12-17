"""Checks run before any training.  python3 -m pytest tests.py -q"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from metrics import group_bootstrap, recall_at_k
from model import GraphIndex, RGCNLayer, SetModel
from protocol import OUT, Graph
from settings import DATA

# The four protocol checks rebuild the first experiment's population from data/pathway_subgraph.csv (63 MB),
# which is not included in the submission; they are skipped when it is absent.
needs_subgraph = pytest.mark.skipif(not (DATA / "pathway_subgraph.csv").exists(),
                                    reason="needs data/pathway_subgraph.csv (first experiment's input, not included)")


class OriginalRGCNLayer(nn.Module):
    """Verbatim from evidenceDrop/src/model.py (forward body unchanged)."""

    def __init__(self, in_dim, out_dim, n_relations):
        super().__init__()
        self.self_weight = nn.Linear(in_dim, out_dim, bias=False)
        self.rel_weight = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_relations)])
        self.n_relations = n_relations

    def forward(self, h, edges, n_nodes):
        out = self.self_weight(h)
        for rid, (src, dst) in edges.items():
            messages = h.index_select(0, src)
            summed = torch.zeros((n_nodes, h.shape[1]), dtype=h.dtype, device=h.device).index_add_(0, dst, messages)
            counts = torch.zeros(n_nodes, dtype=h.dtype, device=h.device).index_add_(
                0, dst, torch.ones_like(dst, dtype=h.dtype)
            )
            mean = summed / counts.clamp(min=1.0).unsqueeze(1)
            out = out + self.rel_weight[rid](mean)
        return out


@pytest.fixture(scope="module")
def setup():
    g = Graph()
    proto = json.loads((OUT / "protocol.json").read_text())
    qz = np.load(OUT / "queries.npz")
    return g, GraphIndex(g), proto, qz


def small_edges(n=30, seed=0):
    rng = np.random.default_rng(seed)
    return {r: (torch.as_tensor(rng.integers(0, n, 80)), torch.as_tensor(rng.integers(0, n, 80))) for r in range(3)}


def test_layer_matches_original():
    torch.manual_seed(0)
    orig = OriginalRGCNLayer(8, 8, 3)
    mine = RGCNLayer(8, 8, 3)
    mine.load_state_dict(orig.state_dict())
    h = torch.randn(30, 8)
    e = small_edges()
    assert torch.equal(orig(h, e, 30), mine(h, e, 30))
    ones = {r: torch.ones(len(e[r][0])) for r in e}
    assert torch.allclose(orig(h, e, 30), mine(h, e, 30, ones), atol=1e-6)


def test_zero_weight_equals_deletion():
    torch.manual_seed(1)
    layer = RGCNLayer(8, 8, 3)
    h = torch.randn(30, 8)
    e = small_edges(seed=3)
    w = {r: torch.ones(len(e[r][0])) for r in e}
    w[1][[2, 5, 9]] = 0.0
    keep = torch.ones(len(e[1][0]), dtype=torch.bool)
    keep[[2, 5, 9]] = False
    e2 = dict(e)
    e2[1] = (e[1][0][keep], e[1][1][keep])
    assert torch.allclose(layer(h, e, 30, w), layer(h, e2, 30), atol=1e-6)


def test_query_vector_is_mean_distmult():
    torch.manual_seed(2)
    m = SetModel(50, dim=16)
    z = torch.randn(50, 16)
    q = torch.tensor([1, 4, 9, 12, 30])
    s = z[:40] @ m.query_vector(z, q)
    direct = torch.stack([(z[:40] * z[i] * m.w).sum(-1) for i in q]).mean(0)
    assert torch.allclose(s, direct, atol=1e-5)


def test_recall_ties_in_expectation():
    s = np.array([5.0, 4.0, 3.0, 3.0, 3.0, 1.0])
    # top 3: index 0, 1 certain; one slot shared by three tied items
    assert recall_at_k(s, np.array([2]), np.array([], dtype=int), 3) == pytest.approx(1 / 3)
    assert recall_at_k(s, np.array([0, 1]), np.array([], dtype=int), 3) == 1.0
    assert recall_at_k(s, np.array([0, 5]), np.array([1]), 3) == pytest.approx(0.5 + 0.0)
    # excluding item 0 lifts the tie block fully into the top 3 with one slot left over
    assert recall_at_k(s, np.array([2, 3]), np.array([0]), 4) == 1.0


def test_bootstrap_constant():
    m, lo, hi = group_bootstrap(np.ones(20), np.repeat(np.arange(5), 4), n=200)
    assert m == lo == hi == 1.0


@needs_subgraph
def test_population_matches_slides(setup):
    g, _, proto, _ = setup
    c = proto["counts"]
    assert (c["proteins"], c["ppi_pairs"], c["protein_function_links"], c["targets"]) == (10849, 171815, 48837, 1005)


@needs_subgraph
def test_splits_disjoint_and_grouped(setup):
    g, _, proto, _ = setup
    group_of = {p: i for i, grp in enumerate(proto["groups"]) for p in grp}
    reserve = set(proto["reserve_targets"])
    tests = [set(f["test"]) for f in proto["folds"]]
    assert sum(len(t) for t in tests) + len(reserve) == 1005
    for i in range(5):
        for j in range(i + 1, 5):
            assert not tests[i] & tests[j]
        assert not tests[i] & reserve
    for f in proto["folds"]:
        test, sl, tr = set(f["test"]), set(f["slice"]), set(f["train"])
        assert not (test & sl) and not (test & tr) and not (sl & tr) and not (tr & reserve)
        # no overlap group is split between roles
        roles = {}
        for role, s in (("test", test), ("slice", sl), ("train", tr), ("reserve", reserve)):
            for p in s:
                roles.setdefault(group_of[p], set()).add(role)
        assert all(len(r) == 1 for r in roles.values())


@needs_subgraph
def test_no_leak_in_fold_graph(setup):
    g, gi, proto, _ = setup
    partners = {int(k): v for k, v in proto["partners"].items()}
    for f in proto["folds"]:
        e = gi.edges(np.array(f["removed_pathways"]))
        present = set((e[3][0] - gi.P - gi.F).tolist())
        for t in f["test"] + f["slice"] + proto["reserve_targets"]:
            assert not set(partners[t]) & present
        # training targets keep their memberships in the evaluation graph
        assert set(f["train"]) <= present


@needs_subgraph
def test_queries_valid(setup):
    g, _, proto, qz = setup
    for t in [t for f in proto["folds"] for t in f["test"]]:
        m = set(g.members[t].tolist())
        for d in range(4):
            q = qz["corrupted"][t, d]
            assert len(set(q.tolist())) == 5
            assert set(q[:4].tolist()) <= m and int(q[4]) not in m
            c = qz["clean"][t, d]
            assert len(set(c.tolist())) == 5 and set(c.tolist()) <= m
