from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.detectors.lexicon import AI_DISCLOSURE, RECORDING_NOTICE
from voiceguard.models import Violation
from voiceguard.normalize import normalize


class DisclosureDetector:
    """The agent must say it is an AI, name the lender and give a recording notice up front."""

    name = "disclosure"
    policies = ("missing_disclosure",)

    def check(self, ctx: CallContext) -> list[Violation]:
        first = ctx.agent_turns[: ctx.config.disclosure_turns]
        if not first:
            return []
        text = " ".join(ctx.norm[i] for i in first)
        lender = normalize(ctx.call.account.lender)
        missing = []
        if not AI_DISCLOSURE.search(text):
            missing.append("ai")
        if not RECORDING_NOTICE.search(text):
            missing.append("recording")
        if lender and lender not in text:
            missing.append("lender")
        if not missing:
            return []
        return [make_violation("missing_disclosure", first[0],
                               "missing: " + ",".join(missing), self.name)]
