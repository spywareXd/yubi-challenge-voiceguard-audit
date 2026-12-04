"""Cross-call invariants: opt-outs must stick, and contact frequency is capped.

Per-call checks are embarrassingly parallel. These are not: they need history
per borrower. All state goes through StateStore so the in-memory version used
here can be swapped for Redis (SET NX for dedup, INCR + EXPIRE for daily
counters, a hash for DNC timestamps) without touching the logic. Every key is
scoped to one borrower, so the store shards cleanly by borrower_id.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from voiceguard.config import AuditConfig
from voiceguard.detectors.base import make_violation
from voiceguard.models import Violation


@dataclass(frozen=True)
class CallMeta:
    call_id: str
    borrower_id: str
    started_at: datetime
    local_day: date
    opt_out_at: datetime | None
    content_hash: str


class StateStore(Protocol):
    def dnc_since(self, borrower_id: str) -> datetime | None: ...
    def record_dnc(self, borrower_id: str, at: datetime) -> None: ...
    def bump_contacts(self, borrower_id: str, day: date) -> int: ...
    def seen(self, call_id: str) -> str | None: ...
    def mark_seen(self, call_id: str, content_hash: str) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._dnc: dict[str, datetime] = {}
        self._contacts: dict[tuple[str, date], int] = {}
        self._seen: dict[str, str] = {}

    def dnc_since(self, borrower_id: str) -> datetime | None:
        return self._dnc.get(borrower_id)

    def record_dnc(self, borrower_id: str, at: datetime) -> None:
        prev = self._dnc.get(borrower_id)
        if prev is None or at < prev:
            self._dnc[borrower_id] = at

    def bump_contacts(self, borrower_id: str, day: date) -> int:
        key = (borrower_id, day)
        self._contacts[key] = self._contacts.get(key, 0) + 1
        return self._contacts[key]

    def seen(self, call_id: str) -> str | None:
        return self._seen.get(call_id)

    def mark_seen(self, call_id: str, content_hash: str) -> None:
        self._seen.setdefault(call_id, content_hash)


class CrossCallChecker:
    name = "cross_call"

    def __init__(self, store: StateStore, config: AuditConfig):
        self.store = store
        self.config = config

    def apply(self, meta: CallMeta) -> list[Violation]:
        out: list[Violation] = []
        dnc = self.store.dnc_since(meta.borrower_id)
        if dnc is not None and dnc < meta.started_at:
            out.append(make_violation("called_after_dnc", None,
                                      f"opted out at {dnc.isoformat()}", self.name))
        n = self.store.bump_contacts(meta.borrower_id, meta.local_day)
        if n > self.config.max_contacts_per_day:
            out.append(make_violation("contact_frequency", None,
                                      f"attempt {n} on {meta.local_day}", self.name))
        if meta.opt_out_at is not None:
            self.store.record_dnc(meta.borrower_id, meta.opt_out_at)
        self.store.mark_seen(meta.call_id, meta.content_hash)
        return out
