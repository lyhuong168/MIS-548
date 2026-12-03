"""Upload the app and the saved model to a Hugging Face Space (Docker).

    py hf_space/deploy.py <your-hf-username>/<space-name>

Log in once first (stores a write token on this computer):  .venv\\Scripts\\hf auth login
The Space is created if it does not exist (public by default; add --private to make it private).
Sends: app.py, gnn_house/, webui/, .streamlit/config.toml, saved_model/ (~200 MB, large files go through
Hugging Face's large-file storage) and the Dockerfile, requirements and README from hf_space/.
Never sends the CSV, .venv, results/ or anything else in the folder.
"""
from __future__ import annotations

import argparse
import glob
import os

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "hf_space")


def files() -> dict[str, str]:
    """path in the Space -> path on this computer"""
    out = {"app.py": "app.py", ".streamlit/config.toml": ".streamlit/config.toml"}
    for pattern in ["gnn_house/*.py", "webui/*.py", "webui/*.css", "webui/*.png", "saved_model/*"]:
        for p in glob.glob(os.path.join(ROOT, pattern)):
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            out[rel] = rel
    for f in ["Dockerfile", "requirements.txt", "README.md"]:
        out[f] = f"hf_space/{f}"
    return {k: os.path.join(ROOT, v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("space", help="<username>/<space-name>, e.g. jdoe/house-price-gnn")
    p.add_argument("--private", action="store_true", help="create the Space as private")
    a = p.parse_args()

    need = ["meta.json", "models.pt", "graph.npz", "tab.pkl", "split.npz"]
    missing = [f for f in need if not os.path.exists(os.path.join(ROOT, "saved_model", f))]
    if missing:
        raise SystemExit(f"saved_model/ is incomplete (missing {', '.join(missing)}): rebuild it first")

    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)
    local = files()
    remote = set(api.list_repo_files(a.space, repo_type="space"))
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in sorted(local.items())]
    # files of an earlier upload that no longer exist here (e.g. a chart that was not drawn this time)
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(remote - set(local) - {".gitattributes"})]
    size = sum(os.path.getsize(v) for v in local.values()) / 1e6
    print(f"uploading {len(local)} files ({size:,.0f} MB) to {a.space} ...")
    api.create_commit(a.space, repo_type="space", operations=ops, commit_message="Deploy app and saved model")
    print(f"done. Build log and app: https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
