#!/usr/bin/env sh
# Start the House Price GNN web app (Mac/Linux).
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
$PY -c "import streamlit, torch, torch_geometric, sklearn, seaborn, sys; sys.exit(tuple(map(int, streamlit.__version__.split('.')[:2])) < (1, 50))" 2>/dev/null \
  || $PY -m pip install -r requirements.txt
exec $PY -m streamlit run app.py
