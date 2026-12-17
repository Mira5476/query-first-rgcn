"""EvidenceDrop's R-GCN encoder and DistMult decoder, applied to the pathway graph.

``RGCNLayer`` is copied from ``evidenceDrop/src/model.py``.  The one addition
is an optional per-edge weight, used only by the deletion test's attribution.
With no weights the forward pass is the original code path, which
``tests.py`` checks against a verbatim copy of the original layer.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from protocol import Graph

# Relations: 0 PPI (both directions), 1 function->protein, 2 protein->function,
# 3 pathway->protein, 4 protein->pathway.
N_RELATIONS = 5
N_TYPES = 3  # protein, function, pathway


class GraphIndex:
    """Node numbering and edge tensors; membership edges filtered per call."""

    def __init__(self, g: Graph):
        self.g = g
        self.P, self.F, self.W = g.n_proteins, g.n_functions, g.n_pathways
        self.n_nodes = self.P + self.F + self.W
        self.type_ids = torch.cat(
            [torch.zeros(self.P), torch.ones(self.F), torch.full((self.W,), 2.0)]
        ).long()
        a, b = torch.as_tensor(g.ppi[:, 0]), torch.as_tensor(g.ppi[:, 1])
        self.ppi = (torch.cat([a, b]), torch.cat([b, a]))
        prot, fn = torch.as_tensor(g.func[:, 0]), torch.as_tensor(g.func[:, 1]) + self.P
        self.f2p = (fn, prot)
        self.p2f = (prot, fn)
        self.memb_pathway = torch.as_tensor(g.memb[:, 0])
        self.memb_protein = torch.as_tensor(g.memb[:, 1])

    def edges(self, removed_pathways: np.ndarray | None = None) -> dict:
        """Message edges with every membership of the removed pathways dropped."""
        keep = torch.ones(len(self.memb_pathway), dtype=torch.bool)
        if removed_pathways is not None and len(removed_pathways):
            mask = np.zeros(self.W, dtype=bool)
            mask[np.asarray(removed_pathways, dtype=int)] = True
            keep = ~torch.as_tensor(mask)[self.memb_pathway]
        pw = self.memb_pathway[keep] + self.P + self.F
        pr = self.memb_protein[keep]
        return {0: self.ppi, 1: self.f2p, 2: self.p2f, 3: (pw, pr), 4: (pr, pw)}


class RGCNLayer(nn.Module):
    """One relation-wise mean aggregation step with a self transformation."""

    def __init__(self, in_dim: int, out_dim: int, n_relations: int):
        super().__init__()
        self.self_weight = nn.Linear(in_dim, out_dim, bias=False)  # W_0
        self.rel_weight = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in range(n_relations)]  # W_r
        )
        self.n_relations = n_relations

    def forward(self, h, edges: dict, n_nodes: int, weights: dict | None = None):
        out = self.self_weight(h)
        for rid, (src, dst) in edges.items():
            messages = h.index_select(0, src)
            if weights is None:
                summed = torch.zeros((n_nodes, h.shape[1]), dtype=h.dtype).index_add_(0, dst, messages)
                counts = torch.zeros(n_nodes, dtype=h.dtype).index_add_(
                    0, dst, torch.ones_like(dst, dtype=h.dtype)
                )
            else:
                w = weights[rid]
                summed = torch.zeros((n_nodes, h.shape[1]), dtype=h.dtype).index_add(
                    0, dst, messages * w.unsqueeze(1)
                )
                counts = torch.zeros(n_nodes, dtype=h.dtype).index_add(0, dst, w)
            mean = summed / counts.clamp(min=1.0).unsqueeze(1)
            out = out + self.rel_weight[rid](mean)
        return out


class Encoder(nn.Module):
    """Two layers, 64 dimensions, relation-wise mean, ReLU between layers.

    Every node carries a trainable entity embedding plus a type embedding,
    as EvidenceDrop's drugs, proteins and phenotypes do.
    """

    def __init__(self, n_nodes: int, dim: int = 64, n_layers: int = 2, init_std: float = 0.1):
        super().__init__()
        self.n_layers = n_layers
        self.entity_emb = nn.Embedding(n_nodes, dim)
        self.type_emb = nn.Embedding(N_TYPES, dim)
        self.layers = nn.ModuleList([RGCNLayer(dim, dim, N_RELATIONS) for _ in range(n_layers)])
        nn.init.normal_(self.entity_emb.weight, std=init_std)
        nn.init.normal_(self.type_emb.weight, std=init_std)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.self_weight.weight)
            for w in layer.rel_weight:
                nn.init.xavier_uniform_(w.weight)

    def forward(self, gi: GraphIndex, edges: dict, weights: dict | None = None):
        h = self.entity_emb.weight + self.type_emb(gi.type_ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, edges, gi.n_nodes, weights)
            if i + 1 < self.n_layers:
                h = F.relu(h)
        return h


class SetModel(nn.Module):
    """Encoder plus DistMult; a query scores a candidate by its mean DistMult."""

    def __init__(self, n_nodes: int, dim: int = 64, init_std: float = 0.1):
        super().__init__()
        self.encoder = Encoder(n_nodes, dim)
        self.w = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.w, std=init_std)

    def query_vector(self, z: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Mean of the query rows times the DistMult weight.

        mean_q sum_j w_j z_qj z_cj = sum_j w_j (mean_q z_qj) z_cj, so this is
        exactly the mean of the five DistMult scores.
        """
        return z.index_select(0, query).mean(0) * self.w

    def score_candidates(self, z, query, n_proteins: int):
        return z[:n_proteins] @ self.query_vector(z, query)

    def consistency(self, z, query):
        """Each query member's mean DistMult score with the other four."""
        zq = z.index_select(0, query)
        pair = (zq * self.w) @ zq.T
        n = len(query)
        return (pair.sum(1) - pair.diagonal()) / (n - 1)
