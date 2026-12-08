"""Transcript segments -> ~45 second chunks -> political chunks with context."""

from __future__ import annotations

import pandas as pd

from .lexicon import Lexicon


def chunk_segments(segments: pd.DataFrame, window_sec: float = 45) -> pd.DataFrame:
    """Merge consecutive transcript segments (start, end, text) into ~window_sec chunks."""
    chunks, texts, start = [], [], None
    for seg in segments.itertuples(index=False):
        if start is None:
            start = seg.start
        texts.append(str(seg.text).strip())
        if seg.end - start >= window_sec:
            chunks.append((start, seg.end, " ".join(texts)))
            texts, start = [], None
    if texts:
        chunks.append((start, segments["end"].iloc[-1], " ".join(texts)))
    out = pd.DataFrame(chunks, columns=["start", "end", "text"])
    out.insert(0, "chunk_idx", range(len(out)))
    return out


def with_context(chunks: pd.DataFrame, ctx: int = 1) -> pd.DataFrame:
    """Add the neighbouring chunks as before/after context.

    Context is what lets the model tell a streamer's reaction apart from the
    clip they're reacting to.
    """
    text = chunks["text"].tolist()
    out = chunks.rename(columns={"text": "focus"}).copy()
    out["before"] = [" ".join(text[max(0, i - ctx):i]) for i in range(len(text))]
    out["after"] = [" ".join(text[i + 1:i + 1 + ctx]) for i in range(len(text))]
    return out


def political_chunks(segments: pd.DataFrame, lexicon: Lexicon, window_sec: float = 45,
                     ctx: int = 1, min_terms: int = 2) -> pd.DataFrame:
    """Chunks whose focus text has at least `min_terms` distinct political terms.

    Requiring two distinct terms (not two hits) keeps one repeated word, like
    "war" in a strategy game, from passing on its own.
    """
    if segments.empty:
        return pd.DataFrame(columns=["chunk_idx", "start", "end", "focus", "before", "after"])
    chunks = with_context(chunk_segments(segments, window_sec), ctx)
    return chunks[chunks["focus"].map(lexicon.distinct_hits) >= min_terms].reset_index(drop=True)


def political_density(segments: pd.DataFrame, lexicon: Lexicon, window_sec: float = 45,
                      min_terms: int = 2) -> dict:
    """Political chunks per hour of stream: used to decide who is worth scoring."""
    if segments.empty:
        return {"hours": 0.0, "chunks": 0, "political_chunks": 0, "per_hour": 0.0}
    chunks = chunk_segments(segments, window_sec)
    pol = int((chunks["text"].map(lexicon.distinct_hits) >= min_terms).sum())
    hours = float(segments["end"].max()) / 3600
    return {"hours": round(hours, 2), "chunks": len(chunks), "political_chunks": pol,
            "per_hour": round(pol / hours, 2) if hours else 0.0}
