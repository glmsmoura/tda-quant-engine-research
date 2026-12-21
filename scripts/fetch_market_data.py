#!/usr/bin/env python3
"""Fetch external market series (thin wrapper around tda_engine.cli)."""

from __future__ import annotations

import sys

from tda_engine.cli import fetch_market_main

if __name__ == "__main__":
    sys.exit(fetch_market_main())
