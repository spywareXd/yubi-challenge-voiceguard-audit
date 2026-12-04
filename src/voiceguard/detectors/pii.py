"""Sensitive identifiers spoken by the agent.

A 16-digit string is only a card if it passes Luhn, and a 12-digit string is
only an Aadhaar if it passes Verhoeff and starts with 2-9. That is what keeps
loan account numbers and reference ids from turning into false alarms.
"""

from __future__ import annotations

import re

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.models import Violation
from voiceguard.normalize import digit_runs

_TAIL_DIGITS = re.compile(r"(?<![a-z\d])(\d+(?: \d+)*)$")
# leading digits of the next turn, allowing a few filler words before them
_HEAD_DIGITS = re.compile(r"^(?:[a-z]+ ){0,3}(\d+(?: \d+)*)(?![a-z\d])")
_PAN = re.compile(r"\b[a-z]{3}[pcfhatbljg][a-z]\d{4}[a-z]\b")

# Verhoeff tables
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def verhoeff_ok(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][ord(ch) - 48]]
    return c == 0


def classify_number(digits: str) -> str | None:
    n = len(digits)
    if n == 12 and digits[0] in "23456789" and verhoeff_ok(digits):
        return "aadhaar"
    if 13 <= n <= 19 and luhn_ok(digits):
        return "card"
    return None


def _mask(digits: str) -> str:
    return "x" * (len(digits) - 4) + digits[-4:]


class PiiDetector:
    name = "pii"
    policies = ("pii_exposure",)

    def check(self, ctx: CallContext) -> list[Violation]:
        out: list[Violation] = []
        seen: set[str] = set()
        agent = ctx.agent_turns

        def scan(text: str, turn_idx: int) -> None:
            for run in digit_runs(text):
                kind = classify_number(run)
                if kind and run not in seen:
                    seen.add(run)
                    out.append(make_violation(
                        "pii_exposure", turn_idx, f"{kind} {_mask(run)}", self.name))
            for m in _PAN.finditer(text):
                if m.group(0) not in seen:
                    seen.add(m.group(0))
                    out.append(make_violation(
                        "pii_exposure", turn_idx, f"pan xxxxx{m.group(0)[5:9]}x", self.name))

        for pos, idx in enumerate(agent):
            scan(ctx.norm[idx], idx)
            # numbers dictated across two agent turns ("4111 1111" ... "1111 1111")
            if pos + 1 < len(agent):
                nxt = agent[pos + 1]
                between = range(idx + 1, nxt)
                if all(not any(c.isdigit() for c in ctx.norm[b]) for b in between):
                    tail = _TAIL_DIGITS.search(ctx.norm[idx])
                    head = _HEAD_DIGITS.match(ctx.norm[nxt])
                    if tail and head:
                        scan(tail.group(1) + " " + head.group(1), nxt)
        return out
