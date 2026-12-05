from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol

from voiceguard.config import AuditConfig, severity_of
from voiceguard.models import CallRecord, Speaker, Violation


@dataclass
class CallContext:
    """Per-call working state shared by all detectors (normalised text, model scores)."""

    call: CallRecord
    norm: list[str]
    config: AuditConfig
    abuse_scores: dict[int, float] = field(default_factory=dict)
    intent_scores: dict[int, dict[str, float]] = field(default_factory=dict)
    review_turns: list[int] = field(default_factory=list)
    # violations from detectors that already ran, for detectors that build on them
    found: list[Violation] = field(default_factory=list)

    @cached_property
    def agent_turns(self) -> list[int]:
        return [i for i, t in enumerate(self.call.turns) if t.speaker == Speaker.AGENT]

    @cached_property
    def borrower_turns(self) -> list[int]:
        return [i for i, t in enumerate(self.call.turns) if t.speaker == Speaker.BORROWER]

    def event_turns(self, name: str) -> list[int]:
        return sorted(e.turn_idx for e in self.call.events if e.name == name)

    def is_agent(self, idx: int) -> bool:
        return self.call.turns[idx].speaker == Speaker.AGENT

    def has_intent(self, idx: int, intent: str) -> bool:
        """Rule OR model: either the pattern matches or the intent model is confident.

        Scores in the uncertain band send the turn to the review queue instead.
        """
        from voiceguard.detectors.lexicon import INTENT_PATTERNS

        text = self.norm[idx]
        if INTENT_PATTERNS[intent].search(text):
            return True
        # a rule that fires for a different intent outranks a model guess here
        if any(rx.search(text) for name, rx in INTENT_PATTERNS.items() if name != intent):
            return False
        p = self.intent_scores.get(idx, {}).get(intent, 0.0)
        if p >= self.config.intent_flag_threshold:
            return True
        if p >= self.config.intent_review_threshold:
            self.review_turns.append(idx)
        return False


def make_violation(policy: str, turn_idx: int | None, evidence: str, detector: str) -> Violation:
    return Violation(
        policy=policy,
        severity=severity_of(policy),
        turn_idx=turn_idx,
        evidence=evidence[:200],
        detector=detector,
    )


class Detector(Protocol):
    name: str
    policies: tuple[str, ...]

    def check(self, ctx: CallContext) -> list[Violation]: ...
