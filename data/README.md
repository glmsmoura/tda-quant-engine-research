# Data Directory

This directory holds data files that are intentionally excluded from Git because
they are large or third-party. See [docs/DATA.md](../docs/DATA.md) for sources,
layout, raw-to-processed reconciliation, provenance and the exact refresh
commands, and [README.md](../README.md) /
[docs/PROJECT_STATUS.md](../docs/PROJECT_STATUS.md) for the project snapshot.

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

## Report provenance

Generated reports in `reports/` include a `provenance` block with the relative
`manifest_path`, `manifest_sha256`, base `git_commit`, `command` and
`generated_at`. The commit and timestamp are informational snapshots of
generation time, not byte-for-byte reproducibility guarantees; regenerate with
`tda-build-dataset` and verify data integrity with
`python scripts/make_data_manifest.py --check`.
