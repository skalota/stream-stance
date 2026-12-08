import numpy as np
import pandas as pd

from stance import store
from stance.chunking import chunk_segments, political_chunks, with_context
from stance.dating import days_to_nearest_event, estimate_dates, holdout_error_days
from stance.lexicon import Lexicon
from stance.profiles import build_profiles
from stance.source import parse_sitemap, transcript_links, upload_date


def segs(*texts, length=15):
    return pd.DataFrame({"start": [i * length for i in range(len(texts))],
                         "end": [(i + 1) * length for i in range(len(texts))], "text": texts})


# ---- lexicon + chunking ----------------------------------------------------

def test_default_lexicon_no_longer_matches_gaming_and_everyday_words():
    lex = Lexicon.default()
    assert lex.matches("I woke up, ran the campaign, the npc said ratio") == []
    assert lex.matches("Trump and the Supreme Court") == ["supreme court", "trump"]
    assert lex.matches("he said it") == []  # word boundaries


def test_chunks_merge_segments_into_windows_and_carry_context():
    chunks = with_context(chunk_segments(segs("a", "b", "c", "d", "e"), window_sec=30))
    assert chunks["focus"].tolist() == ["a b", "c d", "e"]
    assert chunks.loc[1, "before"] == "a b" and chunks.loc[1, "after"] == "e"


def test_political_chunks_need_two_distinct_terms():
    lex = Lexicon(["trump", "tariffs"])
    seg = segs("trump trump trump", "x", "trump and tariffs", "y")
    out = political_chunks(seg, lex, window_sec=30)
    assert out["focus"].tolist() == ["trump and tariffs y"]


# ---- source parsing -----------------------------------------------------------

def test_sitemap_keeps_only_vod_pages():
    xml = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://ex.com/channel/alice</loc></url>
      <url><loc>https://ex.com/channel/alice/123</loc></url>
      <url><loc>https://ex.com/channel/alice/123/summary</loc></url>
      <url><loc>https://ex.com/channel/bob/456/</loc></url></urlset>"""
    m = parse_sitemap(xml, "https://ex.com")
    assert m.values.tolist() == [["alice", "123"], ["bob", "456"]]


def test_vod_page_links_and_upload_date():
    html = '<a href="https://cdn.ex.com/t/9.json">j</a> "https://cdn.ex.com/t/9.txt" {"uploadDate": "2024-11-05T01:00:00Z"}'
    assert transcript_links(html) == {"json": "https://cdn.ex.com/t/9.json", "txt": "https://cdn.ex.com/t/9.txt"}
    assert upload_date(html) == "2024-11-05"


# ---- dating ---------------------------------------------------------------

def test_vod_dates_interpolate_between_calibration_points():
    cal = pd.DataFrame({"vod_id": ["100", "200"], "date": ["2024-01-01", "2024-01-11"]})
    est = estimate_dates(pd.Series(["150", "100"]), cal)
    assert est.dt.strftime("%Y-%m-%d").tolist() == ["2024-01-06", "2024-01-01"]


def test_holdout_error_is_small_when_ids_track_time():
    ids = np.arange(1000, 2000, 5)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta((ids - 1000) / 10, unit="D")
    err = holdout_error_days(pd.DataFrame({"vod_id": ids.astype(str), "date": dates}))
    assert err.max() < 1.0


def test_days_to_nearest_event():
    d = pd.Series(["2024-11-03", "2024-07-20", None])
    out = days_to_nearest_event(d, ["2024-07-21", "2024-11-05"])
    assert out.iloc[0] == 2 and out.iloc[1] == 1 and np.isnan(out.iloc[2])


# ---- store: the duplicate-row regression ----------------------------------------

def test_saving_a_growing_table_twice_does_not_duplicate_rows(tmp_path):
    path = tmp_path / "scores.parquet"
    batch1 = pd.DataFrame({"chunk_id": ["a", "b"], "v": [1, 2]})
    store.append_new(path, batch1, key="chunk_id")
    # The notebook bug: the in-memory table holds batch 1 AND batch 2, and all of it gets saved.
    cumulative = pd.concat([batch1, pd.DataFrame({"chunk_id": ["c"], "v": [3]})])
    store.append_new(path, cumulative, key="chunk_id")
    saved = store.append_new(path, cumulative, key="chunk_id")
    assert saved["chunk_id"].tolist() == ["a", "b", "c"]


# ---- profiles ---------------------------------------------------------------------

def score_row(cid, streamer, **axes):
    row = {"chunk_id": cid, "streamer": streamer}
    for a in ("economic", "social_cultural", "immigration", "foreign_policy"):
        s, c = axes.get(a, (None, None))
        row[f"{a}_score"], row[f"{a}_conf"] = s, c
    return row


def test_one_chunk_scoring_four_axes_counts_as_one_chunk():
    rows = [score_row("1", "s", economic=(80, 1), social_cultural=(80, 1), immigration=(80, 1), foreign_policy=(80, 1)),
            score_row("2", "s", economic=(40, 1))]
    p = build_profiles(pd.DataFrame(rows)).iloc[0]
    assert p.n_scoreable == 2
    assert p.composite == 60.0  # chunk leans 80 and 40, equally weighted; not (4*80+40)/5 = 72


def test_confidence_weights_and_reliability_flags():
    rows = [score_row(str(i), "s", economic=(90, 0.9)) for i in range(10)] + [score_row("x", "s", economic=(10, 0.1))]
    rows += [score_row("y", "t", social_cultural=(70, 1))]
    p = build_profiles(pd.DataFrame(rows)).set_index("streamer")
    assert p.loc["s", "composite"] > 89 and p.loc["s", "reliable"]
    assert not p.loc["t", "reliable"] and np.isnan(p.loc["t", "lo"])


def test_heterodox_flag_when_axes_disagree():
    rows = [score_row(f"e{i}", "s", economic=(85, 1)) for i in range(3)]
    rows += [score_row(f"i{i}", "s", immigration=(15, 1)) for i in range(3)]
    p = build_profiles(pd.DataFrame(rows)).iloc[0]
    assert p.heterodox and p.axis_spread > 25
