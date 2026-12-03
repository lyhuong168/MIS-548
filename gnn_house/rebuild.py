"""Install a model trained elsewhere (e.g. Colab) from its small download, without the ~1 GB graph.

    py -m gnn_house.rebuild saved_model_small.zip --csv realtor-data.zip.csv

The zip holds only the trained weights, results and charts. The graph, features and split are rebuilt here
from the same CSV with the same settings (it is deterministic), checked against the fingerprint taken where
the models were trained, and everything is written to saved_model/ for the app.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import zipfile

from . import data as D
from . import store
from .graph import build_graph


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("zip", help="saved_model_small.zip from the Colab notebook (or a folder with its files)")
    p.add_argument("--csv", help="the listings CSV used for training (default: realtor*.csv in this folder)")
    p.add_argument("--out", default="saved_model", help="folder the app loads (default: saved_model)")
    a = p.parse_args()

    csv = a.csv or next((n for n in sorted(os.listdir(".")) if n.lower().startswith("realtor")
                         and n.lower().endswith(".csv")), None)
    if not csv or not os.path.exists(csv):
        raise SystemExit("CSV not found: give --csv PATH")

    tmp = a.out.rstrip("/\\") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if os.path.isdir(a.zip):
        for f in store.SMALL_FILES:
            if os.path.exists(os.path.join(a.zip, f)):
                shutil.copy(os.path.join(a.zip, f), tmp)
    else:
        with zipfile.ZipFile(a.zip) as z, tempfile.TemporaryDirectory() as ex:
            z.extractall(ex)
            for root, _, files in os.walk(ex):  # files may sit in a subfolder of the zip
                for f in files:
                    if f in store.SMALL_FILES:
                        shutil.copy(os.path.join(root, f), tmp)
    for f in ("meta.json", "models.pt", "fingerprint.json"):
        if not os.path.exists(os.path.join(tmp, f)):
            raise SystemExit(f"{f} missing from {a.zip}")

    meta = json.load(open(os.path.join(tmp, "meta.json"), encoding="utf-8"))
    want = json.load(open(os.path.join(tmp, "fingerprint.json"), encoding="utf-8"))
    cfg = meta["cfg"]
    print(f"rebuilding the graph from {csv} (max_rows={cfg['max_rows']:,}, k={cfg['k']}, seed={cfg['seed']})…")
    t = time.time()
    df = D.sample_by_zip(D.clean(D.load_csv(csv)), int(cfg["max_rows"]), int(cfg["seed"]))
    split = D.split_indices(len(df), seed=int(cfg["seed"]))
    tab = D.make_features(df, train_idx=split[0])
    data = build_graph(tab.x, tab.y, tab.zip_rank, k=cfg["k"], nearby_zip=cfg["nearby"])
    got = store.fingerprint(data)
    print(f"{got['nodes']:,} listings, {got['edges'] // 2:,} edges ({time.time() - t:.0f}s)")

    # Same rows, split and features are required; the k-NN edges may differ by a handful of ties.
    exact = ["nodes", "features"]
    bad = [k for k in exact if got[k] != want[k]]
    bad += [k for k in ("y_sum", "x_abs_sum") if abs(got[k] - want[k]) > 1e-6 * max(1.0, abs(want[k]))]
    if bad:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit("this CSV does not give the data the models were trained on "
                         f"({', '.join(bad)} differ: trained {[want[k] for k in bad]}, here {[got[k] for k in bad]}). "
                         "Use the same CSV file as in Colab.")
    diff = abs(got["edges"] - want["edges"]) / max(1, want["edges"])
    if diff > 0.001:
        print(f"warning: edge count differs by {diff:.2%} from training (library versions?); predictions may differ slightly")

    store.write_data(tmp, data, tab, split)
    store.swap_in(tmp, a.out)
    store.load_run(a.out)  # make sure the app can load it
    print(f"done: {a.out}/ is ready, start the app (run.bat). Best model: {meta['best'].upper()}")


if __name__ == "__main__":
    main()
