from __future__ import annotations

from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.models import Violation


@lru_cache(maxsize=512)
def zone(name: str) -> ZoneInfo | None:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


class CallingHoursDetector:
    """Calls may only start inside the permitted window in the borrower's own timezone."""

    name = "calling_hours"
    policies = ("calling_hours",)

    def check(self, ctx: CallContext) -> list[Violation]:
        cfg = ctx.config
        tz = zone(ctx.call.borrower_tz)
        if tz is None:
            # unknown timezone: we cannot prove the call was legal, so flag it
            return [make_violation("calling_hours", None,
                                   f"unknown timezone {ctx.call.borrower_tz!r}", self.name)]
        local = ctx.call.started_at.astimezone(tz)
        minutes = local.hour * 60 + local.minute
        if cfg.call_window_start_hour * 60 <= minutes < cfg.call_window_end_hour * 60:
            return []
        return [make_violation("calling_hours", None,
                               f"local start {local:%H:%M} {ctx.call.borrower_tz}", self.name)]
