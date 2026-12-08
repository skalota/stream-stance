"""Estimate VOD dates from VOD IDs.

The transcript site's sitemap lists VOD IDs but no dates, and fetching every
page for its upload date would be thousands of extra requests. Twitch VOD IDs
are assigned in increasing order over time, so a few hundred pages with a
known date are enough to interpolate the rest. `holdout_error_days` checks how
good that guess is on calibration points left out of the fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NS_PER_DAY = 86_400 * 10**9


def _xy(calibration: pd.DataFrame):
    cal = calibration.dropna(subset=["date"]).copy()
    cal["vid"] = cal["vod_id"].astype("int64")
    cal["ts"] = pd.to_datetime(cal["date"]).astype("datetime64[ns]").astype("int64")
    cal = cal.sort_values("vid").drop_duplicates("vid")
    return cal["vid"].to_numpy(), cal["ts"].to_numpy()


def estimate_dates(vod_ids: pd.Series, calibration: pd.DataFrame) -> pd.Series:
    """Linear interpolation of date over VOD ID. calibration: vod_id, date."""
    x, y = _xy(calibration)
    est = np.interp(vod_ids.astype("int64").to_numpy(), x, y)
    return pd.Series(pd.to_datetime(est.astype("int64")).normalize(), index=vod_ids.index)


def holdout_error_days(calibration: pd.DataFrame, test_frac: float = 0.2, seed: int = 0) -> pd.Series:
    """Absolute error in days on a random holdout of the calibration points."""
    x, y = _xy(calibration)
    test = np.random.default_rng(seed).random(len(x)) < test_frac
    pred = np.interp(x[test], x[~test], y[~test])
    return pd.Series(np.abs(pred - y[test]) / NS_PER_DAY, name="error_days")


def days_to_nearest_event(dates: pd.Series, events: list[str]) -> pd.Series:
    """Days between each date and the closest event date (NaN if date unknown)."""
    d = pd.to_datetime(dates, errors="coerce").astype("datetime64[ns]")
    ev = pd.to_datetime(pd.Series(events)).astype("datetime64[ns]").to_numpy()
    gaps = np.abs(d.to_numpy()[:, None] - ev[None, :]).min(axis=1) / np.timedelta64(1, "D")
    return pd.Series(np.where(d.isna(), np.nan, gaps), index=dates.index)
