"""Training / evaluation loops.

* full-batch            : small graphs (the whole graph in one step)
* partition mini-batches: big graphs (> PARTITION_AT nodes). Nodes are ordered by zip rank and cut into
  blocks of ~part_size listings; each step trains on one block's induced subgraph (Cluster-GCN,
  Chiang et al. 2019). Pure PyTorch, so it needs no pyg-lib / torch-sparse, and memory stays bounded.
* NeighborLoader        : --minibatch (needs pyg-lib or torch-sparse)
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res, ss_tot = float((err ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"RMSE": float(np.sqrt((err ** 2).mean())), "MAE": float(np.abs(err).mean()),
            "R2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")}


PARTITION_AT = 150_000     # graphs with more nodes than this train in partition mini-batches
PART_SIZE = 50_000         # listings per block


class Partitions:
    """Contiguous location blocks of the graph with their induced (within-block) edges."""

    def __init__(self, data, order_key, part_size=PART_SIZE):
        n = data.num_nodes
        order = torch.from_numpy(np.argsort(np.asarray(order_key), kind="stable"))
        self.n_parts = max(1, -(-n // part_size))
        part = torch.empty(n, dtype=torch.long)
        part[order] = torch.arange(n) * self.n_parts // n
        bounds = torch.searchsorted(part[order], torch.arange(self.n_parts + 1))
        self.nodes = [order[bounds[i]:bounds[i + 1]] for i in range(self.n_parts)]
        local = torch.empty(n, dtype=torch.long)
        for nd in self.nodes:
            local[nd] = torch.arange(len(nd))
        src, dst = data.edge_index
        ps = part[src]
        keep = ps == part[dst]
        self.cut_fraction = 1 - keep.float().mean().item()   # edges dropped between blocks
        ei, pe = torch.stack([local[src[keep]], local[dst[keep]]]), ps[keep]
        idx = torch.argsort(pe, stable=True)
        ei, counts = ei[:, idx], torch.bincount(pe, minlength=self.n_parts).tolist()
        self.edges = list(torch.split(ei, counts, dim=1))

    def __len__(self):
        return self.n_parts


def use_partitions(data, args) -> bool:
    return not getattr(args, "minibatch", False) and data.num_nodes > getattr(args, "partition_at", PARTITION_AT)


def _zorder(loc: np.ndarray, bits: int = 16) -> np.ndarray:
    """Morton (Z-order) code of map positions: nearby places get nearby codes, so blocks cut along it
    are compact regions and most neighbour edges stay inside one block."""
    q = loc.astype(np.float64)
    q = (q - q.min(0)) / np.maximum(q.max(0) - q.min(0), 1e-9)
    q = np.minimum((q * (2 ** bits)).astype(np.uint64), 2 ** bits - 1)
    code = np.zeros(len(q), dtype=np.uint64)
    for b in range(bits):
        code |= ((q[:, 0] >> np.uint64(b)) & np.uint64(1)) << np.uint64(2 * b + 1)
        code |= ((q[:, 1] >> np.uint64(b)) & np.uint64(1)) << np.uint64(2 * b)
    return code


def block_order(data) -> np.ndarray:
    """Node order used to cut blocks: by map position (lat/lon Z-order; zip rank if the model has no
    lat/lon), and inside a place by the main direction of the house features (edges link similar homes,
    so similar homes should land in the same block)."""
    from .graph import HOUSE_COLS
    h = data.x[:, HOUSE_COLS].numpy().astype(np.float64)
    h = h - h.mean(0)
    proj = h @ np.linalg.svd(h[:: max(1, len(h) // 50_000)], full_matrices=False)[2][0]
    loc = getattr(data, "loc", None)
    if loc is not None:
        return np.lexsort((proj, _zorder(loc.numpy())))
    zr = getattr(data, "zip_rank", None)
    return proj if zr is None else np.lexsort((proj, zr.numpy()))


def get_partitions(data, args):
    """Built once per graph and kept on the Data object (all models share it)."""
    if getattr(data, "_parts", None) is None:
        order = block_order(data)
        rank = np.empty(len(order)); rank[order] = np.arange(len(order))
        data._parts = Partitions(data, rank, getattr(args, "part_size", PART_SIZE))
    return data._parts


@torch.no_grad()
def _predict_parts(model, data, parts, device, exact=False):
    """Normalised predictions for every node, one block at a time. exact=False uses only edges inside each
    block (fast, used for validation during training); exact=True adds each block's L-hop neighbourhood,
    so every node sees all its edges, the same result as a full-graph pass."""
    from torch_geometric.utils import k_hop_subgraph
    hops = len(getattr(model, "convs", []))
    if getattr(model, "kind", "") == "gcn":
        hops += 1  # GCN also normalises by the degree of the outermost ring, so it needs one more hop
    out = torch.empty(data.num_nodes)
    for nd, ei in zip(parts.nodes, parts.edges):
        if exact and hops:
            sub, sub_ei, mapping, _ = k_hop_subgraph(nd, hops, data.edge_index, relabel_nodes=True,
                                                     num_nodes=data.num_nodes)
            out[nd] = model(data.x[sub].to(device), sub_ei.to(device)).cpu()[mapping]
        else:
            out[nd] = model(data.x[nd].to(device), ei.to(device)).cpu()
    return out


def _loader(data, nodes, args, shuffle):
    from torch_geometric.loader import NeighborLoader
    return NeighborLoader(data, num_neighbors=[args.fanout] * args.layers, batch_size=args.batch_size,
                          input_nodes=torch.as_tensor(nodes), shuffle=shuffle)


@torch.no_grad()
def predict(model, data, nodes, args, device, y_mean, y_std, exact=True) -> np.ndarray:
    """Predicted log(price) for `nodes`."""
    model.eval()
    if use_partitions(data, args):
        p = _predict_parts(model, data, get_partitions(data, args), device, exact)[torch.as_tensor(nodes)]
    elif args.minibatch:
        out = []
        for b in _loader(data, nodes, args, False):
            b = b.to(device)
            out.append(model(b.x, b.edge_index)[:b.batch_size].cpu())
        p = torch.cat(out)
    else:
        p = model(data.x.to(device), data.edge_index.to(device)).cpu()[torch.as_tensor(nodes)]
    return (p * y_std + y_mean).numpy()


def fit(name, data, split, args, device, writer=None, callback=None):
    tr, va, _ = split
    y_mean, y_std = data.y[tr].mean().item(), data.y[tr].std().item()
    yn = (data.y - y_mean) / y_std
    model = build_model(name, data.x.size(1), hidden=args.hidden, layers=args.layers,
                        dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    hist, best, best_state, bad = [], float("inf"), None, 0
    tr_t = torch.as_tensor(tr)
    parts = get_partitions(data, args) if use_partitions(data, args) else None
    if parts is not None:
        is_train = torch.zeros(data.num_nodes, dtype=torch.bool)
        is_train[tr_t] = True
        # one epoch = n_parts optimiser steps, so it converges in far fewer epochs than full-batch
        patience = min(args.patience, getattr(args, "part_patience", 5))
    else:
        patience = args.patience
    if parts is None and not args.minibatch:
        x, ei, yd = data.x.to(device), data.edge_index.to(device), yn.to(device)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if parts is not None:
            tot, cnt = 0.0, 0
            for j in torch.randperm(len(parts)).tolist():
                nd, ei = parts.nodes[j], parts.edges[j]
                m = is_train[nd]
                if not m.any():
                    continue
                opt.zero_grad()
                out = model(data.x[nd].to(device), ei.to(device))[m.to(device)]
                loss = F.mse_loss(out, yn[nd][m].to(device))
                loss.backward(); opt.step()
                tot += loss.item() * int(m.sum()); cnt += int(m.sum())
            tr_loss = tot / cnt
        elif args.minibatch:
            tot, cnt = 0.0, 0
            for b in _loader(data, tr, args, True):
                b = b.to(device)
                opt.zero_grad()
                out = model(b.x, b.edge_index)[:b.batch_size]
                loss = F.mse_loss(out, ((b.y[:b.batch_size] - y_mean) / y_std))
                loss.backward(); opt.step()
                tot += loss.item() * b.batch_size; cnt += b.batch_size
            tr_loss = tot / cnt
        else:
            opt.zero_grad()
            loss = F.mse_loss(model(x, ei)[tr_t], yd[tr_t])
            loss.backward(); opt.step()
            tr_loss = loss.item()
        pv = predict(model, data, va, args, device, y_mean, y_std, exact=False)
        va_loss = float(((pv - data.y[va].numpy()) ** 2).mean() / y_std ** 2)  # same scale as train loss
        hist.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss})
        if callback:
            callback(name, ep, tr_loss, va_loss)
        if writer:
            writer.add_scalars(f"loss/{name}", {"train": tr_loss, "val": va_loss}, ep)
        if va_loss < best - 1e-5:
            best, bad, best_state = va_loss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
        if ep % 10 == 0 or ep == 1:
            print(f"  [{name}] epoch {ep:3d}  train {tr_loss:.4f}  val {va_loss:.4f}")
    model.load_state_dict(best_state)
    print(f"  [{name}] done in {time.time() - t0:.0f}s, best val loss {best:.4f}")
    return model, hist, y_mean, y_std
