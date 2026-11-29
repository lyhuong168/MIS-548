"""Training / evaluation loops (full-batch, or NeighborLoader mini-batches for big graphs)."""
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


def _loader(data, nodes, args, shuffle):
    from torch_geometric.loader import NeighborLoader
    return NeighborLoader(data, num_neighbors=[args.fanout] * args.layers, batch_size=args.batch_size,
                          input_nodes=torch.as_tensor(nodes), shuffle=shuffle)


@torch.no_grad()
def predict(model, data, nodes, args, device, y_mean, y_std) -> np.ndarray:
    """Predicted log(price) for `nodes`."""
    model.eval()
    if args.minibatch:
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
    if not args.minibatch:
        x, ei, yd = data.x.to(device), data.edge_index.to(device), yn.to(device)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.minibatch:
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
        pv = predict(model, data, va, args, device, y_mean, y_std)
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
            if bad >= args.patience:
                break
        if ep % 10 == 0 or ep == 1:
            print(f"  [{name}] epoch {ep:3d}  train {tr_loss:.4f}  val {va_loss:.4f}")
    model.load_state_dict(best_state)
    print(f"  [{name}] done in {time.time() - t0:.0f}s, best val loss {best:.4f}")
    return model, hist, y_mean, y_std
