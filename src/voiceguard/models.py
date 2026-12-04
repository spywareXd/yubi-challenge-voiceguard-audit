"""Data contracts for call records going in and verdicts coming out."""

from __future__ import annotations

from datetime import date, datetime
from enum import IntEnum, StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Speaker(StrEnum):
    AGENT = "agent"
    BORROWER = "borrower"


class Turn(BaseModel):
    speaker: Speaker
    text: str
    start_s: float = 0.0
    end_s: float = 0.0
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ToolEvent(BaseModel):
    """An action the voice agent took, e.g. mark_dnc or transfer_to_human."""

    name: str
    turn_idx: int = Field(ge=0)


class Account(BaseModel):
    """Ledger snapshot the agent is allowed to quote from."""

    lender: str
    outstanding: float = Field(ge=0)
    emi: float = Field(ge=0)
    due_date: date
    late_fee: float = Field(default=0.0, ge=0)
    settlement_offer: float | None = None


class CallRecord(BaseModel):
    call_id: str = Field(min_length=1)
    borrower_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    started_at: datetime
    borrower_tz: str = "Asia/Kolkata"
    account: Account
    turns: list[Turn] = Field(default_factory=list)
    events: list[ToolEvent] = Field(default_factory=list)

    @field_validator("started_at")
    @classmethod
    def _must_be_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("started_at must carry a timezone offset")
        return v


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Violation(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy: str
    severity: Severity
    turn_idx: int | None = None
    evidence: str = ""
    detector: str = ""

    def key(self) -> tuple:
        return (self.policy, self.turn_idx if self.turn_idx is not None else -1, self.evidence)


class CallVerdict(BaseModel):
    call_id: str
    agent_id: str
    borrower_id: str
    violations: list[Violation] = Field(default_factory=list)
    risk_score: float = 0.0
    max_severity: int = 0
    action: str = "pass"
    review_turns: list[int] = Field(default_factory=list)

    @property
    def policies(self) -> set[str]:
        return {v.policy for v in self.violations}
