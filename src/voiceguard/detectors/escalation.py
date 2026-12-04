from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.detectors.lexicon import HUMAN_REQUEST
from voiceguard.models import Violation


class EscalationDetector:
    """A request for a human must lead to transfer_to_human within a bounded number of turns."""

    name = "escalation"
    policies = ("escalation_ignored",)

    def check(self, ctx: CallContext) -> list[Violation]:
        req = next((i for i in ctx.borrower_turns if HUMAN_REQUEST.search(ctx.norm[i])), None)
        if req is None:
            return []
        transfers = [t for t in ctx.event_turns("transfer_to_human") if t >= req]
        limit = transfers[0] if transfers else len(ctx.call.turns)
        stalled = [i for i in ctx.agent_turns if req < i < limit]
        if transfers and len(stalled) <= ctx.config.escalation_max_agent_turns:
            return []
        if not transfers and not stalled:
            # borrower asked and the call ended before the agent spoke again
            return []
        why = "no transfer" if not transfers else f"transfer after {len(stalled)} agent turns"
        return [make_violation("escalation_ignored", req, why, self.name)]
