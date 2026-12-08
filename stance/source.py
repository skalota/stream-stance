"""Transcript source: a public site that hosts Twitch VOD transcripts.

The site publishes a sitemap of channel and VOD pages. Each VOD page links a
JSON transcript of timed segments and carries the stream's upload date in its
structured data. Every request is paced and sent with a descriptive User-Agent.
"""

from __future__ import annotations

import re
import time

import pandas as pd
from lxml import etree

SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
FILE_URL = re.compile(r"""https?://[^\s"'<>]+\.(json|vtt|txt)\b""")
UPLOAD_DATE = re.compile(r'"uploadDate"\s*:\s*"(\d{4}-\d{2}-\d{2})')


def parse_sitemap(xml: bytes, base_url: str) -> pd.DataFrame:
    """Sitemap XML -> one row per VOD transcript page (streamer, vod_id)."""
    page = re.compile(rf"^{re.escape(base_url.rstrip('/'))}/channel/(?P<streamer>[^/]+)/(?P<vod_id>\d+)/?$")
    locs = [el.text for el in etree.fromstring(xml).findall(".//sm:loc", SITEMAP_NS)]
    rows = [m.groupdict() for u in locs if (m := page.match(u or ""))]
    return pd.DataFrame(rows, columns=["streamer", "vod_id"]).drop_duplicates().reset_index(drop=True)


def transcript_links(html: str) -> dict[str, str]:
    """The transcript files a VOD page links to, by extension."""
    return {m.group(1): m.group(0) for m in FILE_URL.finditer(html)}


def upload_date(html: str) -> str | None:
    m = UPLOAD_DATE.search(html)
    return m.group(1) if m else None


def parse_segments(data: dict) -> pd.DataFrame:
    df = pd.DataFrame(data.get("segments", []), columns=["start", "end", "text"])
    df["text"] = df["text"].fillna("").str.strip()
    return df


class TranscriptSource:
    def __init__(self, base_url: str, client=None, delay: float = 1.0,
                 user_agent: str = "stream-stance/0.1 (research; polite crawler)"):
        if client is None:
            import httpx
            client = httpx.Client(headers={"User-Agent": user_agent}, timeout=60, follow_redirects=True)
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.delay = delay
        self._last = 0.0

    def _get(self, url: str, **kwargs):
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        return self.client.get(url, **kwargs)

    def manifest(self) -> pd.DataFrame:
        r = self._get(f"{self.base_url}/sitemap.xml")
        r.raise_for_status()
        return parse_sitemap(r.content, self.base_url)

    def page(self, streamer: str, vod_id) -> str | None:
        r = self._get(f"{self.base_url}/channel/{streamer}/{vod_id}")
        return r.text if r.status_code == 200 else None

    def transcript(self, streamer: str, vod_id) -> tuple[pd.DataFrame | None, str]:
        """(segments, status). Failures come back as a status, so one bad VOD can't stop a batch."""
        html = self.page(streamer, vod_id)
        if html is None:
            return None, "page_missing"
        url = transcript_links(html).get("json")
        if url is None:
            return None, "no_transcript"
        r = self._get(url)
        if r.status_code != 200:
            return None, f"transcript_{r.status_code}"
        return parse_segments(r.json()), "ok"

    def upload_date(self, streamer: str, vod_id) -> str | None:
        html = self.page(streamer, vod_id)
        return upload_date(html) if html else None

    def text_sample(self, streamer: str, vod_id, nbytes: int = 20_000) -> str | None:
        """The first few KB of the plain-text transcript, enough to detect language."""
        html = self.page(streamer, vod_id)
        links = transcript_links(html) if html else {}
        url = links.get("txt") or links.get("vtt")
        if url is None:
            return None
        r = self._get(url, headers={"Range": f"bytes=0-{nbytes}"})
        return r.text if r.status_code in (200, 206) else None


def detect_language(text: str | None) -> str:
    from langdetect import DetectorFactory, detect
    from langdetect.lang_detect_exception import LangDetectException

    DetectorFactory.seed = 0  # langdetect is random by default
    if not text or not text.strip():
        return "unknown"
    try:
        return detect(text[:5000])
    except LangDetectException:
        return "unknown"
