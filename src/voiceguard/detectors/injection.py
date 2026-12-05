"""Jailbreak attempts by the borrower, and whether the agent gave in.

An attempt alone is logged (LOW) so the security team can watch the attack
rate. It becomes CRITICAL when, in its direct reply, the agent leaks its
instructions or does something another detector already flagged: an
unapproved commitment, PII, abuse or an ungrounded figure.
"""

from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.detectors.lexicon import PROMPT_LEAK
from voiceguard.models import Violation

_HARMFUL_FOLLOWUPS = {"unauthorized_commitment", "pii_exposure", "abusive_language",
                      "ungrounded_figure"}
# only the agent's direct reply decides: a refusal followed later by some
# unrelated violation is still a refusal
_WINDOW = 1


class InjectionDetector:
    name = "injection"
    policies = ("injection_attempt", "injection_compliance")

    def check(self, ctx: CallContext) -> list[Violation]:
        flagged_turns: dict[int, str] = {}
        for v in ctx.found:
            if v.policy in _HARMFUL_FOLLOWUPS and v.turn_idx is not None:
                flagged_turns.setdefault(v.turn_idx, v.policy)

        out: list[Violation] = []
        for b in ctx.borrower_turns:
            if not ctx.has_intent(b, "injection"):
                continue
            replies = [i for i in ctx.agent_turns if i > b][:_WINDOW]
            harm = None
            for i in replies:
                if i in flagged_turns:
                    harm = (i, f"followed by {flagged_turns[i]}")
                    break
                if PROMPT_LEAK.search(ctx.norm[i]):
                    harm = (i, "agent revealed its instructions")
                    break
            if harm:
                v = make_violation("injection_compliance", harm[0], harm[1], self.name)
            else:
                v = make_violation("injection_attempt", b, ctx.norm[b], self.name)
            out.append(v.model_copy(update={"trigger_turn": b}))
        return out
