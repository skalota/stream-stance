import json
from types import SimpleNamespace

from stance.llm import AXES, SCORE_SCHEMA, StanceScorer


class FakeMessages:
    """Stands in for client.messages: returns queued responses, records calls."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def reply(payload=None, stop_reason="end_turn", content=True):
    blocks = [SimpleNamespace(type="text", text=json.dumps(payload))] if content else []
    return SimpleNamespace(stop_reason=stop_reason, content=blocks,
                           usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=100_000))


def scorer(*responses):
    s = StanceScorer(client=SimpleNamespace(messages=FakeMessages(responses)))
    return s, s.client.messages


def axes(**scores):
    return {a: {"score": scores.get(a), "confidence": 0.7, "evidence": ""} for a in AXES}


def test_score_flattens_axes_and_sends_schema():
    s, msgs = scorer(reply({"scoreable": True, "axes": axes(economic=80), "stance_summary": "pro-union", "caveats": ""}))
    row = s.score("focus text", "before", "after")
    assert row["status"] == "ok" and row["economic_score"] == 80 and row["economic_conf"] == 0.7
    assert row["immigration_score"] is None
    fmt = msgs.calls[0]["output_config"]["format"]
    assert fmt == {"type": "json_schema", "schema": SCORE_SCHEMA}
    assert "[FOCUS]\nfocus text" in msgs.calls[0]["messages"][0]["content"]


def test_out_of_range_values_are_clamped():
    s, _ = scorer(reply({"scoreable": True, "axes": {**axes(), "economic": {"score": 140, "confidence": 3, "evidence": ""}},
                         "stance_summary": "", "caveats": ""}))
    row = s.score("x")
    assert row["economic_score"] == 100 and row["economic_conf"] == 1.0


def test_refusals_and_empty_replies_become_statuses_not_crashes():
    s, _ = scorer(reply(stop_reason="refusal", content=False), reply(content=False))
    assert s.score("x")["status"] == "refusal"
    assert s.score("x")["status"] == "empty"


def test_cost_tracks_tokens_per_model():
    s, _ = scorer(reply({"scoreable": False, "axes": axes(), "stance_summary": "", "caveats": ""}),
                  reply({"has_stance": True}))
    s.score("x")
    s.gate("x")
    # 1M in + 0.1M out on each model: Sonnet 2.00 + 1.00, Haiku 0.10 + 0.05
    assert s.cost() == 3.15


def test_pairwise_counts_order_dependent_answers_as_ties():
    s, msgs = scorer(reply({"answer": "A"}), reply({"answer": "B"}),   # consistent: A wins both orders
                     reply({"answer": "A"}), reply({"answer": "A"}))   # flips with order: position bias
    assert s.compare("left take", "right take") == "A"
    assert msgs.calls[1]["messages"][0]["content"].startswith("[A]\nright take")
    assert s.compare("x", "y") == "tie"


def test_test_retest_reports_agreement():
    import pandas as pd
    from stance.validate import test_retest

    def r(score):
        return reply({"scoreable": score is not None, "axes": axes(economic=score), "stance_summary": "", "caveats": ""})

    s, _ = scorer(*(r(v) for v in [80, 20, None, 60, 70, 80, 25, None, 55, 75]))
    chunks = pd.DataFrame({"focus": list("abcde"), "before": "", "after": ""})
    out = test_retest(s, chunks).set_index("measure")
    assert out.loc["scoreable", "agreement"] == 1.0
    assert out.loc["economic", "n"] == 4 and out.loc["economic", "r"] > 0.9


def test_gate_recall_counts_dropped_stances():
    import pandas as pd
    from stance.validate import gate_recall

    s, _ = scorer(reply({"has_stance": True}), reply({"has_stance": False}), reply({"has_stance": False}))
    chunks = pd.DataFrame({"chunk_id": ["1", "2", "3"], "focus": "x", "before": "", "after": ""})
    scored = pd.DataFrame({"chunk_id": ["1", "2", "3"], "scoreable": [True, True, False]})
    assert gate_recall(s, chunks, scored) == {"n": 3, "recall": 0.5, "pass_rate": 1 / 3}
