"""The four stages, each resumable: manifest -> chunks -> scores -> profiles.

Every stage writes to data/ and skips work that's already there, so a crash,
a rate limit or a closed laptop costs nothing but a re-run.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import store
from .chunking import political_chunks
from .dating import days_to_nearest_event, estimate_dates, holdout_error_days
from .lexicon import Lexicon
from .llm import StanceScorer
from .profiles import build_profiles
from .source import TranscriptSource, detect_language

log = logging.getLogger(__name__)

BASE_URL = "https://www.twitchtranscripts.com"

# Big US political news days (the July 2024 assassination attempt, the
# conventions and debate, Election Day, the inauguration, the April 2025
# tariff announcement, ...). Streams near these days are where streamers who
# rarely talk politics are most likely to, so they're fetched first.
EVENT_DATES = [
    "2024-07-04", "2024-07-13", "2024-07-21", "2024-08-19", "2024-09-10", "2024-11-05",
    "2024-12-04", "2025-01-20", "2025-01-27", "2025-04-02", "2025-07-04", "2026-02-28",
    "2026-06-23", "2026-07-04",
]


class Paths:
    def __init__(self, root: str | Path = "data"):
        self.root = Path(root)
        self.manifest = self.root / "manifest.parquet"
        self.transcripts = self.root / "transcripts"
        self.chunks = self.root / "chunks.parquet"
        self.scores = self.root / "scores.parquet"
        self.profiles = self.root / "profiles.csv"


def build_manifest(source: TranscriptSource, paths: Paths, calibration_size: int = 200) -> pd.DataFrame:
    """List every VOD, detect each streamer's language, and estimate every VOD's date."""
    manifest = source.manifest()
    log.info("%d VODs from %d streamers", len(manifest), manifest["streamer"].nunique())

    # Language: one transcript sample per streamer is enough.
    first = manifest.sort_values("vod_id").drop_duplicates("streamer")
    langs = {r.streamer: detect_language(source.text_sample(r.streamer, r.vod_id)) for r in first.itertuples()}
    manifest["lang"] = manifest["streamer"].map(langs)

    # Dates: real upload dates for VODs evenly spread across the ID range, then interpolate.
    by_id = manifest.assign(vid=manifest["vod_id"].astype("int64")).sort_values("vid")
    picks = by_id.iloc[np.linspace(0, len(by_id) - 1, min(calibration_size, len(by_id))).astype(int)]
    calibration = pd.DataFrame({"vod_id": picks["vod_id"].to_numpy(),
                                "date": [source.upload_date(r.streamer, r.vod_id) for r in picks.itertuples()]})
    err = holdout_error_days(calibration)
    log.info("date estimate holdout error: median %.1f days, 90th pct %.1f days", err.median(), err.quantile(0.9))
    manifest["est_date"] = estimate_dates(manifest["vod_id"], calibration)
    manifest["days_to_event"] = days_to_nearest_event(manifest["est_date"], EVENT_DATES)

    paths.root.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(paths.manifest, index=False)
    return manifest


def _segments(source: TranscriptSource, paths: Paths, streamer: str, vod_id) -> pd.DataFrame | None:
    cached = paths.transcripts / f"{streamer}_{vod_id}.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    seg, status = source.transcript(streamer, vod_id)
    if seg is None:
        log.info("skip %s/%s: %s", streamer, vod_id, status)
        return None
    cached.parent.mkdir(parents=True, exist_ok=True)
    seg.to_parquet(cached, index=False)
    return seg


def collect_chunks(source: TranscriptSource, paths: Paths, streamers: list[str], lexicon: Lexicon | None = None,
                   target: int = 50, max_vods: int = 25) -> pd.DataFrame:
    """Up to `target` political chunks per streamer, from event-adjacent VODs first, then newest."""
    lexicon = lexicon or Lexicon.default()
    manifest = pd.read_parquet(paths.manifest)
    done = set(store.load(paths.chunks).get("streamer", pd.Series(dtype=str)))
    for streamer in streamers:
        if streamer in done:
            continue
        vods = (manifest[manifest["streamer"] == streamer]
                .assign(vid=lambda d: d["vod_id"].astype("int64"))
                .sort_values(["days_to_event", "vid"], ascending=[True, False])
                .head(max_vods))
        found = []
        for vod_id in vods["vod_id"]:
            seg = _segments(source, paths, streamer, vod_id)
            if seg is not None:
                found.append(political_chunks(seg, lexicon).assign(streamer=streamer, vod_id=str(vod_id)))
            if sum(map(len, found)) >= target:
                break
        if found:
            chunks = pd.concat(found, ignore_index=True).head(target)
            chunks["chunk_id"] = chunks["streamer"] + "|" + chunks["vod_id"] + "|" + chunks["chunk_idx"].astype(str)
            store.append_new(paths.chunks, chunks, key="chunk_id")
        log.info("%s: %d political chunks", streamer, sum(map(len, found)))
    return store.load(paths.chunks)


def score_chunks(scorer: StanceScorer | None, paths: Paths, limit: int | None = None,
                 use_gate: bool = False, save_every: int = 100, dry_run: bool = False) -> pd.DataFrame:
    """Score every chunk that doesn't have a score yet."""
    chunks = store.load(paths.chunks)
    scored = store.load(paths.scores)
    todo = chunks if scored.empty else chunks[~chunks["chunk_id"].isin(scored["chunk_id"])]
    todo = todo.head(limit) if limit else todo
    log.info("%d chunks to score (%d already scored)", len(todo), len(scored))
    if dry_run or todo.empty:
        return scored

    rows = []
    for i, c in enumerate(todo.itertuples(), 1):
        keep = {"chunk_id": c.chunk_id, "streamer": c.streamer, "vod_id": c.vod_id, "chunk_idx": c.chunk_idx}
        if use_gate and scorer.gate(c.focus, c.before, c.after) is False:
            rows.append({**keep, "status": "gated_out", "scoreable": False})
        else:
            rows.append({**keep, **scorer.score(c.focus, c.before, c.after)})
        if i % save_every == 0 or i == len(todo):
            scored = store.append_new(paths.scores, pd.DataFrame(rows), key="chunk_id")
            rows = []
            log.info("scored %d/%d | spent $%.2f", i, len(todo), scorer.cost())
    return scored


def write_profiles(paths: Paths) -> pd.DataFrame:
    scores = store.load(paths.scores)
    profiles = build_profiles(scores[scores["status"] == "ok"])
    profiles.to_csv(paths.profiles, index=False)
    return profiles
