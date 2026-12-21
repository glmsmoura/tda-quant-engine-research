#!/usr/bin/env bash
# Local quality gate: ruff lint/format, mypy, unit tests and integration tests.
set -euo pipefail

python -m ruff check .
python -m ruff format --check .
python -m mypy src
python -m pytest -q -m "not integration"
python -m pytest -q
