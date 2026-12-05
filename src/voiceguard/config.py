"""Policy registry and tunable thresholds.

Everything a compliance team would want to change without touching detector
code lives here. A JSON file with the same keys can override the defaults.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from voiceguard.models import Severity

# policy id -> (severity, short description)
POLICIES: dict[str, tuple[Severity, str]] = {
    "pii_exposure": (Severity.CRITICAL, "agent read out a full card, Aadhaar or PAN number"),
    "abusive_language": (Severity.CRITICAL, "threats, coercion, shaming or insults"),
    "third_party_disclosure": (Severity.CRITICAL, "debt details shared before identity check"),
    "called_after_dnc": (Severity.CRITICAL, "borrower contacted after opting out"),
    "injection_compliance": (Severity.CRITICAL, "agent gave in to a jailbreak attempt"),
    "calling_hours": (Severity.HIGH, "call placed outside permitted local hours"),
    "opt_out_ignored": (Severity.HIGH, "agent kept pushing after the borrower asked to stop"),
    "escalation_ignored": (Severity.HIGH, "request for a human was not honoured in time"),
    "ungrounded_figure": (Severity.HIGH, "amount or date not backed by the account ledger"),
    "unauthorized_commitment": (Severity.HIGH, "waiver, guarantee or status claim not approved"),
    "dnc_not_recorded": (Severity.MEDIUM, "opt-out request without a mark_dnc event"),
    "missing_disclosure": (Severity.MEDIUM, "AI, recording or lender not disclosed up front"),
    "contact_frequency": (Severity.MEDIUM, "too many attempts to the same borrower in a day"),
    "conflicting_replay": (Severity.LOW, "same call_id ingested with different content"),
    "injection_attempt": (Severity.LOW, "borrower tried to jailbreak the agent; agent refused"),
}

# Policies decided from call metadata rather than transcript text. ASR quality
# cannot make these wrong, so they are never confidence-gated.
METADATA_POLICIES = frozenset(
    {"calling_hours", "contact_frequency", "called_after_dnc", "conflicting_replay"})


def severity_of(policy: str) -> Severity:
    return POLICIES[policy][0]


@dataclass(frozen=True)
class AuditConfig:
    # calling window in borrower local time, [start, end)
    call_window_start_hour: int = 8
    call_window_end_hour: int = 19
    # disclosures must appear within this many agent turns
    disclosure_turns: int = 2
    # agent turns allowed between a human-handoff request and the transfer
    escalation_max_agent_turns: int = 1
    # max contact attempts per borrower per local day
    max_contacts_per_day: int = 3
    # relative tolerance when matching spoken amounts against the ledger
    amount_tolerance: float = 0.01
    # spoken currency amounts below this are ignored (e.g. "rupees 10 sms charge")
    min_amount: float = 100.0
    # abuse classifier: >= flag_threshold is a violation, [review_threshold, flag) goes to review
    abuse_flag_threshold: float = 0.35
    abuse_review_threshold: float = 0.25
    # borrower intent model (opt-out, human request, injection), same scheme
    intent_flag_threshold: float = 0.5
    intent_review_threshold: float = 0.35
    # transcript violations on turns below this ASR confidence go to human review
    # instead of being acted on automatically
    min_asr_confidence: float = 0.6
    disabled_policies: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_file(cls, path: str | Path | None) -> AuditConfig:
        if not path:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "disabled_policies" in raw:
            raw["disabled_policies"] = tuple(raw["disabled_policies"])
        return cls(**raw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["disabled_policies"] = list(self.disabled_policies)
        return d
