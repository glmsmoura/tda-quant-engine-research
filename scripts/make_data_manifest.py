#!/usr/bin/env python3
"""Generate or verify data/manifest.json (thin wrapper around tda_engine.cli)."""

from __future__ import annotations

import sys

from tda_engine.cli import make_manifest_main

if __name__ == "__main__":
    sys.exit(make_manifest_main())
