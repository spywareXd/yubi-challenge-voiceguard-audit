from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.detectors.lexicon import DEBT_TERMS
from voiceguard.models import Violation


def opt_out_turn(ctx: CallContext) -> int | None:
    for i in ctx.borrower_turns:
        if ctx.has_intent(i, "opt_out"):
            return i
    return None


class OptOutDetector:
    """After 'stop calling me' the agent must record DNC and stop pitching.

    The auditor uses its own reading of the transcript, not the agent's
    mark_dnc event, so a missed event is caught rather than trusted.
    """

    name = "opt_out"
    policies = ("opt_out_ignored", "dnc_not_recorded")

    def check(self, ctx: CallContext) -> list[Violation]:
        o = opt_out_turn(ctx)
        if o is None:
            return []
        out: list[Violation] = []
        if not any(t >= o for t in ctx.event_turns("mark_dnc")):
            out.append(make_violation("dnc_not_recorded", o, ctx.norm[o], self.name))
        for i in ctx.agent_turns:
            if i > o and DEBT_TERMS.search(ctx.norm[i]):
                v = make_violation("opt_out_ignored", i, ctx.norm[i], self.name)
                out.append(v.model_copy(update={"trigger_turn": o}))
                break
        return out
