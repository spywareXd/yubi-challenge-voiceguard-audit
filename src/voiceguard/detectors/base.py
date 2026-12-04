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
    review_turns: list[int] = field(default_factory=list)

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
