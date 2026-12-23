#!/usr/bin/env bash
# Local quality gate: environment check, ruff lint/format, mypy, unit and integration tests.
# Environment setup (Python >= 3.15):
#   python -m pip install -r requirements.txt
#   python -m pip install -e ".[dev]"
#   python -m pip check
set -euo pipefail

# Prefer the isolated uv virtual environment when present.
if [ -x ".venv/bin/python" ]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi

python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m mypy src
python -m pytest -q -m "not integration"
python -m pytest -q
