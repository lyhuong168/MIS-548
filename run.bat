@echo off
rem Double-click to start the House Price GNN web app.
cd /d "%~dp0"

rem Prefer the project venv, else the py launcher, else python.
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul && (set "PY=py") || (set "PY=python")
)

rem Install requirements only if something is missing or Streamlit is too old.
%PY% -c "import streamlit, torch, torch_geometric, sklearn, seaborn, sys; sys.exit(tuple(map(int, streamlit.__version__.split('.')[:2])) < (1, 50))" >nul 2>nul
if errorlevel 1 (
    echo Installing requirements...
    %PY% -m pip install -r requirements.txt
)

%PY% -m streamlit run app.py
pause
