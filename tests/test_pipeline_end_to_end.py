import pandas as pd

from stance.pipeline import Paths, collect_chunks, score_chunks, write_profiles


class FakeSource:
    def __init__(self):
        self.fetched = []

    def transcript(self, streamer, vod_id):
        self.fetched.append(vod_id)
        text = ["trump and tariffs again", "gameplay", "immigration and deportation", "more gameplay"]
        return pd.DataFrame({"start": [0, 45, 90, 135], "end": [45, 90, 135, 180], "text": text}), "ok"


class FakeScorer:
    def __init__(self):
        self.calls = 0

    def score(self, focus, before, after):
        self.calls += 1
        row = {"status": "ok", "scoreable": True, "stance_summary": "", "caveats": ""}
        for a in ("economic", "social_cultural", "immigration", "foreign_policy"):
            row[f"{a}_score"], row[f"{a}_conf"] = (70, 0.8) if a == "immigration" else (None, None)
        return row

    def cost(self):
        return 0.0


def test_stages_run_and_resume_without_redoing_work(tmp_path):
    paths = Paths(tmp_path)
    pd.DataFrame({"streamer": ["s"] * 3, "vod_id": ["30", "10", "20"],
                  "days_to_event": [5.0, 1.0, None]}).to_parquet(paths.manifest)
    source = FakeSource()

    chunks = collect_chunks(source, paths, ["s"], target=3)
    assert source.fetched == ["10", "30"]      # nearest-to-event VOD first, stop once target is met
    assert len(chunks) == 3

    collect_chunks(source, paths, ["s"], target=3)
    assert source.fetched == ["10", "30"]      # resumed: nothing fetched again

    scorer = FakeScorer()
    score_chunks(scorer, paths, save_every=2)
    score_chunks(scorer, paths, save_every=2)
    assert scorer.calls == 3                   # second run scored nothing new

    profile = write_profiles(paths).iloc[0]
    assert profile["n_scoreable"] == 3 and profile["immigration"] == 70
