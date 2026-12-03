"""Run the full experiment:  python -m gnn_house.main --csv realtor-data.csv
                           python -m gnn_house.main --synthetic 20000      (smoke test, no download)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from . import data as D
from .graph import build_graph, graph_stats
from .report import attention_example, error_by_state, loss_curves, results_table, scatter
from .train import fit, predict


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", help="Path to realtor-data.csv (Kaggle USA Real Estate Dataset)")
    p.add_argument("--synthetic", type=int, default=0, help="Use N rows of generated data instead of a CSV")
    p.add_argument("--max-rows", type=int, default=100_000, help="Subsample whole zip codes up to ~this many rows")
    p.add_argument("--models", nargs="+", default=["mlp", "gcn", "sage", "gat"])
    p.add_argument("--k", type=int, default=10, help="k for same/adjacent-zip comps edges")
    p.add_argument("--zip-weight", type=float, default=1.0, help="weight of zip-rank distance for comps edges")
    p.add_argument("--no-latlon", action="store_true",
                   help="ablation: no lat/lon features and zip-rank edges (the old behaviour)")
    p.add_argument("--loc-weight", type=float, default=10.0,
                   help="weight of lat/lon distance (degrees) for comps edges; nearby-zip edges use 1/10 of it")
    p.add_argument("--no-nearby-zip", action="store_true", help="ablation: drop the nearby-zip edge set")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2, help="2-3 recommended (over-smoothing)")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--minibatch", action="store_true", help="NeighborLoader mini-batches (needs pyg-lib or torch-sparse)")
    p.add_argument("--fanout", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--tensorboard", action="store_true")
    return p.parse_args()


def main():
    a = parse()
    if a.minibatch:
        try:
            import pyg_lib  # noqa: F401
        except ImportError:
            try:
                import torch_sparse  # noqa: F401
            except ImportError:
                raise SystemExit("--minibatch needs pyg-lib or torch-sparse: see README (Colab section)")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.synthetic:
        df = D.synthetic_frame(a.synthetic, a.seed)
    elif a.csv:
        df = D.load_csv(a.csv)
    else:
        raise SystemExit("give --csv PATH or --synthetic N")
    df = D.sample_by_zip(D.clean(df), a.max_rows, a.seed)
    print(f"{len(df):,} listings, {df.zip_code.nunique():,} zips, {df.state.nunique()} states")

    split = D.split_indices(len(df), seed=a.seed)
    tab = D.make_features(df, train_idx=split[0], use_latlon=not a.no_latlon)
    data = build_graph(tab.x, tab.y, tab.zip_rank, k=a.k, zip_weight=a.zip_weight,
                       nearby_zip=not a.no_nearby_zip, loc=tab.loc, loc_weight=a.loc_weight,
                       nearby_loc_weight=a.loc_weight / 10)
    stats = graph_stats(data)
    print("graph:", stats)

    writer = None
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(a.out, "tb"))

    test = split[2]
    preds, hists, models = {}, {}, {}
    for name in a.models:
        print(f"== {name.upper()}")
        model, hist, ym, ys = fit(name, data, split, a, device, writer)
        preds[name] = predict(model, data, test, a, device, ym, ys)
        hists[name], models[name] = hist, model

    table = results_table(preds, data, tab.meta, test)
    print("\n" + table.round(4).to_string(index=False))
    table.to_csv(os.path.join(a.out, "results.csv"), index=False)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(table.round(4).to_markdown(index=False))
    json.dump({"args": vars(a), "graph": stats, "features": tab.feature_names},
              open(os.path.join(a.out, "run_info.json"), "w"), indent=2, default=str)

    y_test = data.y[test].numpy()
    loss_curves(hists, os.path.join(a.out, "loss_curves.png"))
    best = table.iloc[table.RMSE.argmin()].Model.lower()
    scatter(y_test, preds[best], best, os.path.join(a.out, "pred_vs_actual.png"))
    error_by_state(preds, data, tab.meta, test, os.path.join(a.out, "error_by_state.png"))
    if "gat" in models:
        node = attention_example(models["gat"], data, tab.meta, test, os.path.join(a.out, "gat_attention.png"), device)
        print("GAT attention example node:", node)
    print(f"outputs written to {a.out}/")


if __name__ == "__main__":
    main()
