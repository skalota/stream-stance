"""Chunk scores -> per-streamer profiles with uncertainty.

The unit of evidence is the chunk, not the axis score. One chunk can score
on several axes, and those scores come from the same 45 seconds of speech, so
they aren't independent. Each chunk's axis scores are first averaged into a
single chunk lean (weighted by confidence). The streamer's composite and its
95% interval then come from the spread across chunks. Counting every axis
score as its own observation would make the interval look tighter than the
evidence supports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .llm import AXES

MIN_CHUNKS = 10     # fewer scoreable chunks than this: report, but flag as unreliable
HETERODOX_SPREAD = 25  # std of per-axis means; above this, one composite hides real disagreement


def _chunk_leans(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    scores = g[[f"{a}_score" for a in AXES]].to_numpy(dtype=float)
    conf = g[[f"{a}_conf" for a in AXES]].to_numpy(dtype=float)
    conf = np.where(np.isnan(scores), 0.0, np.nan_to_num(conf, nan=0.5))
    n_axes = (~np.isnan(scores)).sum(axis=1)
    total = conf.sum(axis=1)
    has = total > 0
    lean = (np.nan_to_num(scores) * conf).sum(axis=1)[has] / total[has]
    # Weight each chunk by its MEAN confidence: scoring more axes doesn't make it more evidence.
    return lean, total[has] / n_axes[has]


def profile(g: pd.DataFrame) -> dict:
    lean, weight = _chunk_leans(g)
    n = len(lean)
    rec = {"n_chunks": len(g), "n_scoreable": n, "composite": np.nan, "lo": np.nan, "hi": np.nan}
    if n:
        mean = float((lean * weight).sum() / weight.sum())
        se = lean.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rec.update(composite=round(mean, 1), lo=round(mean - 1.96 * se, 1), hi=round(mean + 1.96 * se, 1))
    axis_means = []
    for a in AXES:
        s = g[f"{a}_score"].astype(float)
        has = s.notna()
        w = g.loc[has, f"{a}_conf"].astype(float).fillna(0.5)
        rec[f"{a}_n"] = int(has.sum())
        rec[a] = round(float(np.average(s[has], weights=w)), 1) if has.any() and w.sum() > 0 else np.nan
        if rec[f"{a}_n"] >= 3:
            axis_means.append(rec[a])
    rec["axis_spread"] = round(float(np.std(axis_means, ddof=1)), 1) if len(axis_means) >= 2 else np.nan
    rec["heterodox"] = bool(rec["axis_spread"] >= HETERODOX_SPREAD) if len(axis_means) >= 2 else False
    rec["reliable"] = n >= MIN_CHUNKS
    return rec


def build_profiles(scores: pd.DataFrame) -> pd.DataFrame:
    """scores: one row per chunk (chunk_id, streamer, <axis>_score, <axis>_conf)."""
    scores = scores.drop_duplicates("chunk_id")  # belt and braces; see store.py
    rows = [{"streamer": s, **profile(g)} for s, g in scores.groupby("streamer")]
    return pd.DataFrame(rows).sort_values("n_scoreable", ascending=False).reset_index(drop=True)
