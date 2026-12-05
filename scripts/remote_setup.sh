#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m experiment.data --output data
python -m pytest -q
python -m experiment.selfcheck
echo "Ready. Run the baseline inference commands from README.md."
