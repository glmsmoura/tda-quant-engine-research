# Data Directory

This directory holds data files that are intentionally excluded from Git because
they are large or third-party. See [docs/DATA.md](../docs/DATA.md) for sources,
layout, provenance and the exact refresh commands.

- `raw/` is **immutable**: never edit files in place; refresh from source and
  regenerate `manifest.json` only after review.
- `processed/` and `external/` are reproducible outputs of the scripts in
  `scripts/`.
- `manifest.json` records SHA-256 checksums, byte sizes, row and column counts
  for every tracked data file.

Verify integrity at any time:

```bash
python scripts/make_data_manifest.py --check
```
