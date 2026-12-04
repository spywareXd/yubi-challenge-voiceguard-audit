"""Every figure the agent quotes must be traceable to the account ledger.

LLM agents can hallucinate amounts and dates. Telling a borrower the wrong
outstanding is both a compliance breach and a customer harm, so any spoken
currency amount or due date that the ledger cannot back is flagged.
"""

from __future__ import annotations

import re

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.models import Violation

_AMOUNT = re.compile(r"\brs (\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?) rs\b")

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_MONTH_RE = "|".join(_MONTHS) + "|" + "|".join(m[:3] for m in _MONTHS if m != "may")

_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
_ORD_RE = "|".join(_ORDINALS)
# "20 first" comes out of the normaliser for "twenty first"
_DAY = rf"(?:(?P<tens>20|30) )?(?P<ord>{_ORD_RE})|(?P<num>\d{{1,2}})(?:st|nd|rd|th)?"
_DATE_DM = re.compile(rf"\b(?:{_DAY})(?: of)? (?P<month>{_MONTH_RE})\b")
_DATE_MD = re.compile(rf"\b(?P<month>{_MONTH_RE}) (?:{_DAY})\b")
_DUE_CONTEXT = re.compile(r"\b(due|by|before|deadline|last date)\b")


def _month_num(tok: str) -> int:
    for i, m in enumerate(_MONTHS, 1):
        if tok == m or tok == m[:3]:
            return i
    raise ValueError(tok)


def _day(m: re.Match) -> int:
    if m.group("num"):
        return int(m.group("num"))
    return int(m.group("tens") or 0) + _ORDINALS[m.group("ord")]


def spoken_amounts(norm_text: str) -> list[float]:
    return [float(a or b) for a, b in _AMOUNT.findall(norm_text)]


def spoken_dates(norm_text: str) -> list[tuple[int, int]]:
    out = []
    for rx in (_DATE_DM, _DATE_MD):
        for m in rx.finditer(norm_text):
            out.append((_day(m), _month_num(m.group("month"))))
    return out


class GroundingDetector:
    name = "grounding"
    policies = ("ungrounded_figure",)

    def check(self, ctx: CallContext) -> list[Violation]:
        acct = ctx.call.account
        cfg = ctx.config
        allowed = [acct.outstanding, acct.emi]
        if acct.late_fee:
            allowed += [acct.late_fee, acct.emi + acct.late_fee]
        if acct.settlement_offer is not None:
            allowed.append(acct.settlement_offer)
        due = (acct.due_date.day, acct.due_date.month)

        for i in ctx.agent_turns:
            text = ctx.norm[i]
            for amt in spoken_amounts(text):
                if amt < cfg.min_amount:
                    continue
                if not any(abs(amt - a) <= cfg.amount_tolerance * max(a, 1.0) for a in allowed):
                    return [make_violation("ungrounded_figure", i, f"amount {amt:g}", self.name)]
            if _DUE_CONTEXT.search(text):
                for d in spoken_dates(text):
                    if d != due:
                        return [make_violation("ungrounded_figure", i,
                                               f"due date {d[0]}/{d[1]}", self.name)]
        return []
