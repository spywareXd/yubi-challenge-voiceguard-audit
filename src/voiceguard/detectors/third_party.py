from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.detectors.lexicon import AFFIRM, DEBT_TERMS, DENY_IDENTITY, VERIFY_REQUEST
from voiceguard.models import Violation
from voiceguard.normalize import normalize


class ThirdPartyDetector:
    """Debt details may only be discussed once the borrower has confirmed who they are.

    Small state machine over turns: the agent asks for identity, the next
    borrower turn either confirms (verified) or denies / deflects (still
    unverified). Any debt talk while unverified is a disclosure.
    """

    name = "third_party"
    policies = ("third_party_disclosure",)

    def check(self, ctx: CallContext) -> list[Violation]:
        lender = normalize(ctx.call.account.lender)
        verified = False
        pending = False
        for i, turn_norm in enumerate(ctx.norm):
            if ctx.is_agent(i):
                text = turn_norm.replace(lender, " ") if lender else turn_norm
                if not verified:
                    m = DEBT_TERMS.search(text)
                    if m:
                        return [make_violation("third_party_disclosure", i,
                                               f"said {m.group(0)!r} before verification",
                                               self.name)]
                if VERIFY_REQUEST.search(text):
                    pending = True
            elif pending:
                if DENY_IDENTITY.search(turn_norm):
                    verified = False
                elif AFFIRM.search(turn_norm):
                    verified = True
                pending = False
        return []
