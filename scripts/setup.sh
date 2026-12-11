#!/usr/bin/env bash
# One-command setup from a clean macOS or Linux machine (owner: Toishybekova Arailym).
# Usage:  bash scripts/setup.sh
# Safe to run again: it never overwrites .env, the data or the trained model.
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n==> %s\n' "$1"; }

say "Checking Python"
PY=$(command -v python3 || command -v python || true)
[ -n "$PY" ] || { echo "Python 3.9+ is not installed. Get it from https://www.python.org/downloads/"; exit 1; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), sys.version' \
  || { echo "Python 3.9 or newer is needed."; exit 1; }
"$PY" --version

say "Virtual environment .venv"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "packages installed"

if [ "$(uname)" = "Darwin" ]; then
  say "macOS: OpenMP (libomp) for LightGBM"
  if python -c "import lightgbm" 2>/dev/null; then
    echo "LightGBM loads fine"
  elif command -v brew >/dev/null; then
    brew install libomp
  else
    echo "LightGBM needs libomp. Install Homebrew from https://brew.sh (it asks for your Mac"
    echo "password; typing is invisible), run the 'Next steps' it prints, then: brew install libomp"
    exit 1
  fi
fi

say "Settings file .env"
if [ -f .env ]; then
  echo ".env already exists, not touched"
else
  cp .env.example .env
  echo "created .env from .env.example: put your GEMINI_API_KEY in it (or set LLM_BACKEND=template)"
fi

say "Data"
if [ -f data/application_train.csv ]; then
  echo "data/application_train.csv found"
else
  echo "data/application_train.csv NOT found: training will use SYNTHETIC data (not real results)."
  echo "Download it from https://www.kaggle.com/competitions/home-credit-default-risk/data"
fi

say "Model"
if [ -f models/creditrisk.joblib ]; then
  echo "trained model found (run 'python scripts/train.py' to retrain)"
else
  python scripts/train.py
fi

say "Tests"
python -m pytest -q

say "Done. Start the app with:"
echo "  source .venv/bin/activate && streamlit run app/streamlit_app.py"
