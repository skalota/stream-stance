"""Checks to run before trusting a scoring run, each on a small sample.

test_retest   score the same chunks twice; do the calls and the numbers hold up?
gate_recall   does the cheap gate keep the chunks the main scorer finds a stance in?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .llm import AXES, StanceScorer


def test_retest(scorer: StanceScorer, chunks: pd.DataFrame) -> pd.DataFrame:
    """Agreement between two scoring passes over the same chunks, per axis."""
    runs = [pd.DataFrame([scorer.score(c.focus, c.before, c.after) for c in chunks.itertuples()])
            for _ in range(2)]
    a, b = runs
    rows = [{"measure": "scoreable", "n": len(a),
             "agreement": float((a["scoreable"] == b["scoreable"]).mean())}]
    for ax in AXES:
        x, y = a[f"{ax}_score"].astype(float), b[f"{ax}_score"].astype(float)
        both = x.notna() & y.notna()
        rows.append({"measure": ax, "n": int(both.sum()),
                     "r": float(np.corrcoef(x[both], y[both])[0, 1]) if both.sum() > 3 else np.nan,
                     "mean_abs_diff": float((x[both] - y[both]).abs().mean()) if both.any() else np.nan})
    return pd.DataFrame(rows)


def gate_recall(scorer: StanceScorer, chunks: pd.DataFrame, scored: pd.DataFrame) -> dict:
    """Of the chunks the scorer found scoreable, how many would the gate have kept?

    The gate only saves money if its recall is high: every stance it drops is
    evidence the profile never sees.
    """
    merged = chunks.merge(scored[["chunk_id", "scoreable"]], on="chunk_id")
    kept = pd.Series([scorer.gate(c.focus, c.before, c.after) for c in merged.itertuples()], index=merged.index)
    has_stance = merged["scoreable"] == True  # noqa: E712 (column holds True/False/None)
    return {
        "n": len(merged),
        "recall": float(kept[has_stance].fillna(True).mean()) if has_stance.any() else np.nan,
        "pass_rate": float(kept.fillna(True).mean()),  # share of chunks that would still be scored
    }
