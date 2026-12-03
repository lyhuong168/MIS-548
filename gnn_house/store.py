"""Save a finished training run to a folder and load it back, so the app opens with trained models.

Folder layout (written to a temp folder first, then swapped in, so a crash never leaves half a model):
    meta.json      settings, best model, data summary, when it was trained
    results.csv    the results table
    models.pt      state_dict of every trained model
    graph.npz      node features, targets, edges (int32), zip ranks (compressed: ~10x smaller, same numbers;
                   graph.pt from older saves still loads)
    tab.pkl        feature encoding (medians, scaling, zip list) and listing metadata, for new-home prediction
    split.npz      train / validation / test node ids
    *.png          the charts
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .models import build_model
from .predict import HomePredictor

CHARTS = ["loss.png", "scatter.png", "state.png", "att.png"]


def save_run(folder: str, *, models: dict, cfg: dict, data: Data, tab, split, table: pd.DataFrame, stats: dict,
             charts_dir: str, best: str, has_att: bool, source: str) -> str:
    tmp = folder.rstrip("/\\") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    df_meta = tab.meta
    meta = {
        "trained_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),  # with UTC offset (Colab runs on UTC)
        "source": source, "cfg": cfg, "best": best, "has_att": bool(has_att),
        "n": int(data.num_nodes), "in_dim": int(data.x.size(1)),
        "states": sorted(map(str, df_meta.state.unique())), "zip_default": int(df_meta.zip_code.median()),
        "stats": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in stats.items()},
    }
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    table.to_csv(os.path.join(tmp, "results.csv"), index=False)
    torch.save({n: m.state_dict() for n, m in models.items()}, os.path.join(tmp, "models.pt"))
    with open(os.path.join(tmp, "fingerprint.json"), "w", encoding="utf-8") as f:
        json.dump(fingerprint(data), f, indent=2)
    write_data(tmp, data, tab, split)
    for c in CHARTS:
        if os.path.exists(os.path.join(charts_dir, c)):
            shutil.copy(os.path.join(charts_dir, c), tmp)
    swap_in(tmp, folder)
    return folder


# The small files: enough to rebuild the rest from the same CSV (see gnn_house/rebuild.py).
SMALL_FILES = ["meta.json", "results.csv", "models.pt", "fingerprint.json"] + CHARTS


def fingerprint(data: Data) -> dict:
    """Checksums of the graph, to confirm a rebuild from the CSV matches the graph the models were trained on."""
    return {"nodes": int(data.num_nodes), "features": int(data.x.size(1)), "edges": int(data.edge_index.size(1)),
            "y_sum": float(data.y.double().sum()), "x_abs_sum": float(data.x.double().abs().sum())}


def write_data(folder: str, data: Data, tab, split):
    """The large files: node features, edges, feature encoding and split."""
    arrays = {"x": data.x.numpy(), "y": data.y.numpy(), "edge_index": data.edge_index.to(torch.int32).numpy()}
    if getattr(data, "zip_rank", None) is not None:
        arrays["zip_rank"] = data.zip_rank.numpy()
    np.savez_compressed(os.path.join(folder, "graph.npz"), **arrays)
    with open(os.path.join(folder, "tab.pkl"), "wb") as f:  # x / y already live in the graph file
        pickle.dump({k: v for k, v in vars(tab).items() if k not in ("x", "y")}, f)
    np.savez(os.path.join(folder, "split.npz"), train=split[0], val=split[1], test=split[2])


def swap_in(tmp: str, folder: str):
    """Replace folder with tmp, so a crash never leaves half a model."""
    old = folder.rstrip("/\\") + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(folder):
        os.replace(folder, old)
    os.replace(tmp, folder)
    shutil.rmtree(old, ignore_errors=True)
    return folder


def has_saved(folder: str) -> bool:
    return all(os.path.exists(os.path.join(folder, f)) for f in ("meta.json", "models.pt")) and graph_file(folder) is not None


def graph_file(folder: str) -> str | None:
    for f in ("graph.npz", "graph.pt"):
        if os.path.exists(os.path.join(folder, f)):
            return os.path.join(folder, f)
    return None


def read_graph(folder: str) -> dict:
    path = graph_file(folder)
    if path.endswith(".npz"):
        with np.load(path) as z:
            return {k: torch.from_numpy(z[k]) for k in z.files}
    return torch.load(path, weights_only=False)


def load_run(folder: str, device=None) -> dict:
    """Returns the same dict the app builds after training (table, charts folder, predictor, ...)."""
    from .data import Tabular
    device = device or torch.device("cpu")
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    g = read_graph(folder)
    data = Data(x=g["x"], y=g["y"], edge_index=g["edge_index"].long())
    if g.get("zip_rank") is not None:
        data.zip_rank = g["zip_rank"]
    with open(os.path.join(folder, "tab.pkl"), "rb") as f:
        tab = Tabular(x=data.x.numpy(), y=data.y.numpy(), **pickle.load(f))
    sp = np.load(os.path.join(folder, "split.npz"))
    split = (sp["train"], sp["val"], sp["test"])
    cfg = meta["cfg"]
    states = torch.load(os.path.join(folder, "models.pt"), weights_only=False)
    models = {}
    for name, sd in states.items():
        m = build_model(name, meta["in_dim"], hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
        m.load_state_dict(sd)
        models[name] = m.to(device).eval()
    return dict(
        table=pd.read_csv(os.path.join(folder, "results.csv")), best=meta["best"], stats=meta["stats"], out=folder,
        has_att=meta["has_att"] and os.path.exists(os.path.join(folder, "att.png")), n=meta["n"],
        states=meta["states"], zip_default=meta["zip_default"], trained_at=meta["trained_at"],
        source=meta["source"], saved=True,
        predictor=HomePredictor(models, data, tab, split, device, k=cfg["k"], nearby_zip=cfg["nearby"]))
