"""MLP baseline + GCN / GraphSAGE / GAT regressors (2-3 layers to avoid over-smoothing)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=128, layers=2, dropout=0.2, **_):
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index=None):          # edge_index ignored: no-graph baseline
        for lin in self.lins:
            x = F.dropout(F.relu(lin(x)), self.dropout, self.training)
        return self.out(x).squeeze(-1)


class GNN(nn.Module):
    """kind in {gcn, sage, gat}. Each layer = message passing over neighbours + own features."""

    def __init__(self, in_dim, hidden=128, layers=2, dropout=0.2, kind="gcn", heads=4, **_):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        self.convs = nn.ModuleList()
        d = in_dim
        for _i in range(layers):
            if kind == "gcn":
                self.convs.append(GCNConv(d, hidden))
            elif kind == "sage":
                self.convs.append(SAGEConv(d, hidden, aggr="mean"))
            elif kind == "gat":
                self.convs.append(GATConv(d, hidden // heads, heads=heads, dropout=dropout))
            else:
                raise ValueError(kind)
            d = hidden
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, edge_index, return_attention=False):
        attn = None
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, self.dropout, self.training)
            if return_attention and self.kind == "gat" and i == len(self.convs) - 1:
                x, attn = conv(x, edge_index, return_attention_weights=True)
            else:
                x = conv(x, edge_index)
            x = F.relu(x)
        out = self.out(F.dropout(x, self.dropout, self.training)).squeeze(-1)
        return (out, attn) if return_attention else out


def build_model(name: str, in_dim: int, **kw) -> nn.Module:
    return MLP(in_dim, **kw) if name == "mlp" else GNN(in_dim, kind=name, **kw)
