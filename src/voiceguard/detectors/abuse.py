from __future__ import annotations

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.models import Violation


class AbuseDetector:
    """Turns classifier scores into violations; the uncertain band goes to review.

    Scores are computed in a batch for the whole chunk before detectors run
    (see engine), because vectorising one turn at a time is ~20x slower.
    """

    name = "abuse_classifier"
    policies = ("abusive_language",)

    def check(self, ctx: CallContext) -> list[Violation]:
        cfg = ctx.config
        out = []
        for i in ctx.agent_turns:
            p = ctx.abuse_scores.get(i, 0.0)
            if p >= cfg.abuse_flag_threshold:
                out.append(make_violation("abusive_language", i,
                                          f"p={p:.2f} {ctx.norm[i]}", self.name))
            elif p >= cfg.abuse_review_threshold:
                ctx.review_turns.append(i)
        return out
