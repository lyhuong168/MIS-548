"""Results table and figures: loss curves, predicted-vs-actual, error by state, GAT attention."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from .train import metrics

sns.set_theme(style="whitegrid")

# colours the figures use; use_app_theme() swaps them for the web app's beige/terracotta look
COLORS = {"train": None, "val": None, "points": None, "diag": "red", "target": "tab:red", "nb": "tab:blue",
          "edge": "black", "label": "white", "models": None}


def use_app_theme(model_colors: dict | None = None):
    """Transparent light figures for the Streamlit app's beige theme (the CLI keeps the default white style)."""
    ink, muted, grid = "#2b2620", "#6f665a", "#e2d8c6"
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
        "axes.edgecolor": grid, "grid.color": grid, "text.color": ink, "axes.labelcolor": muted,
        "axes.titlecolor": ink, "xtick.color": muted, "ytick.color": muted, "legend.frameon": False,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"]})
    COLORS.update(train="#b4532a", val="#9c9284", points="#b4532a", diag="#2b2620", target="#d9825a",
                  nb="#e6dac6", edge="#c46a42", label="#2b2620", models=model_colors)


def results_table(preds: dict, data, meta, test, sparse_max=5) -> pd.DataFrame:
    y = data.y[test].numpy()
    m = meta.iloc[test]
    sparse = (m.zip_count <= sparse_max).to_numpy()
    miss = m.size_missing.to_numpy()
    rows = []
    for name, p in preds.items():
        r = {"Model": name.upper(), **metrics(y, p)}
        r["RMSE (sparse zips)"] = metrics(y[sparse], p[sparse])["RMSE"] if sparse.any() else np.nan
        r["RMSE (size missing)"] = metrics(y[miss], p[miss])["RMSE"] if miss.any() else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    if "MLP" in df.Model.values:
        base = df.loc[df.Model == "MLP", "RMSE"].iloc[0]
        df["RMSE vs MLP"] = ((df.RMSE - base) / base * 100).map("{:+.1f}%".format)
    return df


def loss_curves(histories: dict, path):
    fig, axes = plt.subplots(1, len(histories), figsize=(4 * len(histories), 3.0), sharey=True, squeeze=False)
    for ax, (name, h) in zip(axes[0], histories.items()):
        h = pd.DataFrame(h)
        ax.plot(h.epoch, h.train_loss, label="train", color=COLORS["train"])
        ax.plot(h.epoch, h.val_loss, label="val", color=COLORS["val"])
        ax.set_title(name.upper()); ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("MSE (standardised log price)"); axes[0][0].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def scatter(y, p, name, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.scatter(y, p, s=3, alpha=.25, color=COLORS["points"])
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "--", color=COLORS["diag"], lw=1)
    ax.set_xlabel("actual log(price)"); ax.set_ylabel("predicted log(price)")
    ax.set_title(f"{name.upper()} - predicted vs actual (test)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def error_by_state(preds, data, meta, test, path, top=15):
    m = meta.iloc[test].reset_index(drop=True)
    y = data.y[test].numpy()
    rows = [{"state": s, "model": n.upper(), "RMSE": np.sqrt(np.mean((p[idx] - y[idx]) ** 2))}
            for n, p in preds.items() for s, idx in m.groupby("state").indices.items() if len(idx) >= 20]
    df = pd.DataFrame(rows)
    keep = m.state.value_counts().index[:top]
    df = df[df.state.isin(keep)]
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(df, x="state", y="RMSE", hue="model", order=list(keep), ax=ax, palette=COLORS["models"])
    ax.set_title(f"Test RMSE (log price) by state, {top} largest states")
    ax.set_xlabel(""); plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.0, 1.0), title=None)  # beside the bars, never over them
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return df


@torch.no_grad()
def attention_example(model, data, meta, test, path, device, top=8):
    """Draw one test home with the neighbours GAT attends to most (last layer, mean over heads)."""
    from torch_geometric.utils import k_hop_subgraph
    model.eval()
    deg = torch.bincount(data.edge_index[1], minlength=data.num_nodes)
    cand = [i for i in test if deg[i] >= top]
    if not cand:
        return None
    node = int(cand[0])
    # run GAT only on the node's L-hop neighbourhood (same result for this node, works on huge graphs)
    subset, sub_ei, _, _ = k_hop_subgraph(node, len(model.convs), data.edge_index, relabel_nodes=True,
                                          num_nodes=data.num_nodes)
    _, (e, alpha) = model(data.x[subset].to(device), sub_ei.to(device), return_attention=True)
    e, alpha = subset[e.cpu()], alpha.mean(1).cpu()   # back to global node ids
    sel = (e[1] == node) & (e[0] != node)
    nb, w = e[0][sel], alpha[sel]
    order = w.argsort(descending=True)[:top]
    nb, w = nb[order].tolist(), w[order].tolist()
    g = nx.Graph()
    for n_, w_ in zip(nb, w):
        g.add_edge(node, n_, w=w_)
    pos = nx.spring_layout(g, seed=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    nx.draw_networkx_edges(g, pos, width=[1 + 14 * g[node][n_]["w"] / max(w) for n_ in nb], alpha=.6, edge_color=COLORS["edge"], ax=ax)
    labels = {node: f"TARGET\n${meta.price[node]:,.0f}", **{n_: f"${meta.price[n_]:,.0f}" for n_ in nb}}
    nx.draw_networkx_nodes(g, pos, node_color=[COLORS["target"]] + [COLORS["nb"]] * len(nb), node_size=900, ax=ax)
    nx.draw_networkx_labels(g, pos, labels, font_size=7, font_color=COLORS["label"], ax=ax)
    ax.set_title(f"GAT attention: home in zip {meta.zip_code[node]} ({meta.state[node]})\n"
                 "edge width = attention weight (neighbour prices shown)")
    ax.axis("off"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return node
