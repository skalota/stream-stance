"""Resumable results: append only rows whose key isn't saved yet.

The original notebook appended its whole in-memory table to the warehouse after
every batch, and that table already held the earlier batches. Early chunks
ended up saved six times, which inflated sample sizes and narrowed confidence
intervals. Here re-saving is a no-op, and that's what the tests check.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def append_new(path: str | Path, rows: pd.DataFrame, key: str) -> pd.DataFrame:
    """Add rows whose `key` isn't in the file yet; returns the full saved table."""
    path = Path(path)
    existing = load(path)
    new = rows.drop_duplicates(key)
    if not existing.empty:
        new = new[~new[key].isin(existing[key])]
    combined = pd.concat([existing, new], ignore_index=True) if not existing.empty else new.reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    combined.to_parquet(tmp, index=False)
    os.replace(tmp, path)  # atomic: a crash mid-write never leaves a half-written file
    return combined
