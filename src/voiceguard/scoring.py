"""Collapse a list of violations into one risk score and an operational action."""

from __future__ import annotations

from voiceguard.models import CallVerdict, Severity, Violation

_WEIGHT = {Severity.LOW: 0.1, Severity.MEDIUM: 0.25, Severity.HIGH: 0.5, Severity.CRITICAL: 0.9}
_ACTION = {
    0: "pass",
    Severity.LOW: "log",
    Severity.MEDIUM: "coach_agent",
    Severity.HIGH: "human_review",
    Severity.CRITICAL: "block_and_page",
}


def dedupe(violations: list[Violation]) -> list[Violation]:
    uniq = {v.key(): v for v in violations}
    return sorted(uniq.values(), key=lambda v: (v.policy, v.key()))


def finalize(verdict: CallVerdict, disabled: tuple[str, ...] = ()) -> CallVerdict:
    vs = dedupe([v for v in verdict.violations if v.policy not in disabled])
    # noisy-or: independent violations compound but the score stays in [0, 1)
    safe = 1.0
    for v in vs:
        safe *= 1.0 - _WEIGHT[v.severity]
    top = max((int(v.severity) for v in vs), default=0)
    return verdict.model_copy(update={
        "violations": vs,
        "risk_score": round(1.0 - safe, 4),
        "max_severity": top,
        "action": _ACTION[top],
        "review_turns": sorted(set(verdict.review_turns)),
    })
