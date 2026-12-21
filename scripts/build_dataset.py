#!/usr/bin/env python3
"""Build the Phase 0 dataset (thin wrapper around tda_engine.cli)."""

from __future__ import annotations

import sys

from tda_engine.cli import build_dataset_main

if __name__ == "__main__":
    sys.exit(build_dataset_main())
