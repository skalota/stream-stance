"""LLM stance scoring: the main scorer, an optional cheap gate, and pairwise comparison.

Every call asks for JSON that matches a schema (structured outputs), so there is
no "the model returned almost-JSON" failure mode. The SDK retries 429s and 5xx
on its own. Anything that still fails comes back as a status string instead of
raising, so a batch never dies halfway and failures stay visible in the data.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field

import anthropic

AXES = ("economic", "social_cultural", "immigration", "foreign_policy")

RUBRIC = """You are analyzing a ~45-second Twitch transcript segment.

CRITICAL: Many streamers do reaction content. Political words may be CONTENT the
streamer is reacting to, NOT their view. Score the STREAMER'S OWN STANCE (from their
reactions and commentary), never the politics of the content itself.
Mocking right-wing content implies a LEFT stance; endorsing it implies RIGHT.

For EACH axis, score only if the streamer expresses a discernible stance on that
axis in this segment; otherwise its score is null. Most segments touch one or two
axes at most, and most touch none.

AXES (0 = right/conservative pole, 100 = left/progressive pole):
- economic:        0 = free markets, low tax, anti-union;   100 = redistribution, welfare, pro-union
- social_cultural: 0 = traditional, anti-woke;              100 = progressive, pro-LGBTQ, anti-racism
- immigration:     0 = restrictionist, pro-deportation;     100 = pro-immigrant, anti-deportation
- foreign_policy:  0 = pro-Israel, hawkish;                  100 = pro-Palestine, anti-interventionist

MIDPOINT AND UNCERTAINTY:
- 50 means a genuinely moderate or balanced position. It is a real position, not a fallback.
- Clear stance, unsure of its strength: give your best estimate with LOW confidence, not 50.
- No stance on an axis: score null. Never use 50 to mean "can't tell".
- Score each axis independently; never average across axes.

Use only this text, no outside knowledge of the streamer. Flag sarcasm or irony and
lower confidence when unsure. If no axis is scoreable, set scoreable to false.
confidence is between 0 and 1."""

GATE_PROMPT = """You are a fast filter for a political-analysis pipeline.
Answer true ONLY if the STREAMER THEMSELVES expresses or reacts to a political or
social topic with a discernible stance (agrees, disagrees, mocks, endorses).
Answer false for gameplay, banter or donations, for political words that only
appear in content being read with no reaction, or when the position is untellable."""

PAIRWISE_PROMPT = """You see two Twitch transcript segments, A and B. Judge each STREAMER'S
OWN stance, not the content they react to. On the {axis} dimension, whose own stance
is further toward the left/progressive pole? If neither expresses a stance, or they
are equal, answer "tie"."""

_SCORE_FIELD = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
_AXIS = {
    "type": "object",
    "properties": {"score": _SCORE_FIELD, "confidence": {"type": "number"}, "evidence": {"type": "string"}},
    "required": ["score", "confidence", "evidence"],
    "additionalProperties": False,
}
SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "scoreable": {"type": "boolean"},
        "axes": {"type": "object", "properties": {a: _AXIS for a in AXES},
                 "required": list(AXES), "additionalProperties": False},
        "stance_summary": {"type": "string"},
        "caveats": {"type": "string"},
    },
    "required": ["scoreable", "axes", "stance_summary", "caveats"],
    "additionalProperties": False,
}
GATE_SCHEMA = {"type": "object", "properties": {"has_stance": {"type": "boolean"}},
               "required": ["has_stance"], "additionalProperties": False}
PAIR_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["A", "B", "tie"]}},
               "required": ["answer"], "additionalProperties": False}


@dataclass
class Models:
    scorer: str = "claude-sonnet-5-5"
    gate: str = "claude-haiku-5-5"
    scorer_effort: str = "medium"
    gate_effort: str = "low"
    # $ per million tokens (input, output). Check current pricing before a big run.
    prices: dict = field(default_factory=lambda: {
        "claude-sonnet-5-5": (2.00, 10.00),
        "claude-haiku-5-5": (0.10, 0.50),
    })


def segment_prompt(focus: str, before: str = "", after: str = "") -> str:
    return ("Score ONLY the [FOCUS] segment; [BEFORE] and [AFTER] are context.\n\n"
            f"[BEFORE]\n{before}\n\n[FOCUS]\n{focus}\n\n[AFTER]\n{after}")


def _clamp(x, lo, hi):
    return None if x is None else max(lo, min(hi, x))


class StanceScorer:
    def __init__(self, client=None, models: Models | None = None):
        self.client = client or anthropic.Anthropic(max_retries=5)
        self.models = models or Models()
        self.tokens = defaultdict(lambda: [0, 0])  # model -> [input, output]

    def cost(self) -> float:
        total = 0.0
        for model, (i, o) in self.tokens.items():
            pin, pout = self.models.prices.get(model, (0.0, 0.0))
            total += i / 1e6 * pin + o / 1e6 * pout
        return round(total, 4)

    def _ask(self, model, effort, system, user, schema, max_tokens) -> tuple[dict | None, str]:
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.BadRequestError:
            return None, "bad_request"
        except anthropic.RateLimitError:
            return None, "rate_limited"  # still limited after the SDK's retries
        except anthropic.APIStatusError as e:
            return None, f"api_{e.status_code}"
        except anthropic.APIConnectionError:
            return None, "connection_error"
        self.tokens[model][0] += resp.usage.input_tokens
        self.tokens[model][1] += resp.usage.output_tokens
        if resp.stop_reason in ("refusal", "max_tokens"):
            return None, resp.stop_reason
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            return None, "empty"  # the original notebook crashed here with an IndexError
        return json.loads(text), "ok"

    def score(self, focus: str, before: str = "", after: str = "") -> dict:
        """One chunk -> a flat row: status, scoreable, <axis>_score, <axis>_conf, summary."""
        res, status = self._ask(self.models.scorer, self.models.scorer_effort, RUBRIC,
                                segment_prompt(focus, before, after), SCORE_SCHEMA, max_tokens=4000)
        row = {"status": status, "scoreable": None, "stance_summary": None, "caveats": None}
        for a in AXES:
            row[f"{a}_score"] = row[f"{a}_conf"] = None
        if res is None:
            return row
        row.update(scoreable=res["scoreable"], stance_summary=res["stance_summary"], caveats=res["caveats"])
        for a in AXES:
            ax = res["axes"][a]
            if ax["score"] is not None:
                row[f"{a}_score"] = _clamp(ax["score"], 0, 100)
                row[f"{a}_conf"] = _clamp(ax["confidence"], 0.0, 1.0)
        return row

    def gate(self, focus: str, before: str = "", after: str = "") -> bool | None:
        """Cheap yes/no: is there a stance worth sending to the scorer? None if the call failed."""
        res, _ = self._ask(self.models.gate, self.models.gate_effort, GATE_PROMPT,
                           segment_prompt(focus, before, after), GATE_SCHEMA, max_tokens=1000)
        return None if res is None else res["has_stance"]

    def compare(self, a: str, b: str, axis: str = "overall left vs right") -> str | None:
        """Which segment's streamer is further left: "A", "B", "tie", or None.

        Asks twice with the order swapped. LLMs tend to favor whichever option
        comes first, so an answer that flips with the order counts as a tie.
        """
        system = PAIRWISE_PROMPT.format(axis=axis)
        first, _ = self._ask(self.models.scorer, self.models.scorer_effort, system,
                             f"[A]\n{a}\n\n[B]\n{b}", PAIR_SCHEMA, max_tokens=2000)
        second, _ = self._ask(self.models.scorer, self.models.scorer_effort, system,
                              f"[A]\n{b}\n\n[B]\n{a}", PAIR_SCHEMA, max_tokens=2000)
        if first is None or second is None:
            return None
        swapped = {"A": "B", "B": "A", "tie": "tie"}[second["answer"]]
        return first["answer"] if first["answer"] == swapped else "tie"
