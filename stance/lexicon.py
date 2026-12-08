"""Political prefilter: a cheap word match that decides what the LLM sees."""

from __future__ import annotations

import re
from importlib import resources


class Lexicon:
    def __init__(self, terms):
        self.terms = sorted({t.strip().lower() for t in terms if t.strip()}, key=len, reverse=True)
        # Longest first so "radical left" wins over "left"; \b keeps "ai" out of "said".
        self._re = re.compile(r"\b(?:" + "|".join(map(re.escape, self.terms)) + r")\b", re.IGNORECASE)

    @classmethod
    def default(cls) -> "Lexicon":
        text = resources.files("stance").joinpath("political_terms.txt").read_text(encoding="utf-8")
        return cls(line for line in text.splitlines() if not line.startswith("#"))

    def matches(self, text: str) -> list[str]:
        return sorted({m.lower() for m in self._re.findall(text or "")})

    def distinct_hits(self, text: str) -> int:
        return len(self.matches(text))
