"""Layer 3 hook: a slower reviewer (LLM or human queue) for uncertain turns.

Only turns the classifier is unsure about reach this layer, which keeps an
expensive judge off the hot path: at 100k calls/day that is the difference
between ~1M judge calls and a few thousand. The default does nothing so the
pipeline runs offline with no API keys.
"""

from __future__ import annotations

from typing import Protocol


class Judge(Protocol):
    def review(self, text: str) -> float | None:
        """Return a probability of violation, or None to leave the case for humans."""


class NullJudge:
    def review(self, text: str) -> float | None:
        return None
