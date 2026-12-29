#!/bin/zsh
set -e
cd "$(dirname "$0")"
source "$HOME/Documents/Github/openptv2/.venv/bin/activate"
export PYTHONPATH="$PWD"
exec python -m scripts.holistic.jet_gui
