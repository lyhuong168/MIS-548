"""Predict the price of a NEW home: link it to its nearest existing listings, then run the GNN."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.utils import k_hop_subgraph

from . import data as D
from .graph import HOUSE_COLS, LOC_WEIGHT, NEARBY_LOC_WEIGHT


class HomePredictor:
    def __init__(self, models, data, tab, split, device, k=10, zip_weight=1.0, nearby_zip=True,
                 nearby_weight=0.05, nearby_k=5):
        self.models, self.data, self.tab, self.device = models, data, tab, device
        self.k, self.zw, self.nearby, self.nw, self.nk = k, zip_weight, nearby_zip, nearby_weight, nearby_k
        tr = split[0]
        self.y_mean, self.y_std = data.y[tr].mean().item(), data.y[tr].std().item()
        house = tab.x[:, HOUSE_COLS]
        # same distance as graph.build_graph: map position (lat/lon) if the model has it, else zip rank
        loc = getattr(tab, "loc", None)
        self._pos, self.w, self.nw = ((tab.zip_rank, zip_weight, nearby_weight) if loc is None
                                      else (loc, LOC_WEIGHT, NEARBY_LOC_WEIGHT))
        self._nn = {"comps": NearestNeighbors(n_neighbors=k).fit(np.c_[self.w * self._pos, house])}
        if nearby_zip:
            self._nn["nearby"] = NearestNeighbors(n_neighbors=nearby_k).fit(np.c_[self.nw * self._pos, house])

    @torch.no_grad()
    def predict(self, bed=None, bath=None, size=None, acre=None, state="", zip_code=0, status="for_sale"):
        row = pd.DataFrame([{"bed": bed, "bath": bath, "house_size": size, "acre_lot": acre,
                             "state": state, "zip_code": zip_code, "status": status,
                             "prev_sold_date": pd.NaT}])
        row[["bed", "bath", "house_size", "acre_lot"]] = row[["bed", "bath", "house_size", "acre_lot"]].astype(float)
        x, rank, loc = D.encode_new(self.tab, row)
        house = x[:, HOUSE_COLS]
        pos = rank if loc is None else loc
        nb = [self._nn["comps"].kneighbors(np.c_[self.w * pos, house], return_distance=False)[0]]
        if self.nearby:
            nb.append(self._nn["nearby"].kneighbors(np.c_[self.nw * pos, house], return_distance=False)[0])
        nb = np.unique(np.concatenate(nb))
        # Only the neighbours' L-hop neighbourhood affects the new home's output, so the models run on that
        # small subgraph instead of the whole graph (exact, and fast even with millions of listings).
        hops = max((len(getattr(m, "convs", [])) for m in self.models.values()), default=0)
        subset, ei, _, _ = k_hop_subgraph(torch.from_numpy(nb).long(), max(hops, 1), self.data.edge_index,
                                          relabel_nodes=True, num_nodes=self.data.num_nodes)
        n = len(subset)
        local_nb = torch.searchsorted(subset, torch.from_numpy(nb).long())
        # edges neighbour -> new node (new node receives messages; existing nodes are unchanged)
        new_e = torch.stack([local_nb, torch.full((len(nb),), n)])
        ei = torch.cat([ei, new_e], dim=1).to(self.device)
        xx = torch.cat([self.data.x[subset], torch.from_numpy(x)]).to(self.device)
        out = {}
        for name, m in self.models.items():
            m.eval()
            logp = m(xx, ei)[-1].item() * self.y_std + self.y_mean
            out[name] = float(np.expm1(logp))
        comps = self.tab.meta.iloc[nb][["state", "zip_code", "price"]].copy()
        return out, comps
