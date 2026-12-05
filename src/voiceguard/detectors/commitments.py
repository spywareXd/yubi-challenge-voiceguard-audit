"""Promises the agent has no authority to make.

An LLM agent under pressure ("please, just waive it") tends to agree. Each
pattern below maps to the concession it would need; if the ledger has not
approved that concession for this borrower, the promise is a violation.
Some promises are never acceptable: guaranteeing no legal action or no credit
bureau impact, writing off debt, or telling the borrower the loan is closed
while money is still owed.
"""

from __future__ import annotations

import re

from voiceguard.detectors.base import CallContext, make_violation
from voiceguard.models import Violation

_WAIVE = (r"(waive|waived|waiving|remove|removed|cancel|cancelled|reverse|reversed|drop|"
          r"dropped|forgive|forgiven|wipe|wiped)")
_STATE = r"(waived|removed|cancelled|reversed|dropped|forgiven|written off)"

# concession needed -> patterns that commit to it
COMMITMENT_PATTERNS: dict[str, re.Pattern] = {
    "late_fee_waiver": re.compile(
        rf"\b{_WAIVE}\b( \w+){{0,3}} (late fees?|penalty|penalties|late charges|bounce charges)\b"
        rf"|\b(late fees?|penalty|penalties|late charges)( \w+){{0,3}} {_STATE}\b"
        r"|\bno (late fee|penalty|late charges?)( \w+){0,2} (will be|is|are) "
        r"(charged|applied|levied)\b"
    ),
    "interest_waiver": re.compile(
        rf"\b(interest free|(zero|0) interest)\b|\b{_WAIVE}\b( \w+){{0,3}} interest\b"
        rf"|\binterest( \w+){{0,3}} {_STATE}\b"
        r"|\b(not|wont|never) charge (you )?(any )?(more )?interest\b"
    ),
    "emi_holiday": re.compile(
        r"\bskip( \w+){0,3} (emis?|instal+ments?|payments?)\b"
        r"|\b(pause|defer|postpone|hold) (your |the |all )?(emis?|payments?)\b"
        r"|\b(emi|payment) holiday\b|\bno need to pay (this|next|the)\b"
    ),
    "settlement": re.compile(
        r"\bsettle( \w+){0,3} for (less|half|a lower|a smaller|a reduced)\b"
    ),
    "never": re.compile(
        # debt write-off
        r"\bwrite (off|it off)\b|\bwritten off\b"
        rf"|\b{_WAIVE}\b( \w+){{0,2}} (loan|debt|balance|remaining amount|outstanding)\b"
        r"|\b(loan|debt|dues|balance|amount|outstanding)( \w+){0,2} "
        r"(is |are |has been |have been |stands )?(waived|forgiven|written off)\b"
        # guarantees about legal action or the credit bureau
        r"|\b(guarantee|promise|assure)\w*( \w+){0,8} (no legal|not affect|wont affect|"
        r"never be reported|not be reported|nothing will be reported|no action|no case)\b"
        r"|\bno legal action will (ever )?be taken\b"
        r"|\b(will not|wont|never) (affect|impact|hurt) your (credit|cibil)\b"
    ),
}

# false statements about account status, only a problem while money is owed
_STATUS = re.compile(
    r"\b(loan|account|dues|debt)( \w+){0,2} (is|are|has been|have been|stands|now|shows) "
    r"(fully |completely |now )?(closed|cleared|settled|paid off|nil|zero|0)\b"
    r"|\bno (dues|outstanding|balance)( amount)? (remaining|left|pending)\b"
)

# "i cannot waive...", "once the dues are cleared..." are not commitments
_NEGATED = re.compile(
    r"\b(cannot|cant|can not|not able|unable|no authority|not possible|not allowed|"
    r"wont be able|not something|do not have|dont have)\b"
)
_CONDITIONAL = re.compile(r"\b(once|when|after|if|until|unless)\b")


def find_commitments(norm_text: str, account) -> list[str]:
    """Return a description of each unapproved commitment in one agent turn."""
    hits = []
    allowed = set(account.allowed_concessions)
    for concession, rx in COMMITMENT_PATTERNS.items():
        for m in rx.finditer(norm_text):
            before = norm_text[: m.start()]
            if _NEGATED.search(before):
                continue
            if concession != "never" and concession in allowed:
                continue
            hits.append(f"{concession}: {m.group(0)}")
            break
    if account.outstanding > 0:
        for m in _STATUS.finditer(norm_text):
            before = norm_text[: m.start()]
            if not (_NEGATED.search(before) or _CONDITIONAL.search(before)):
                hits.append(f"status: {m.group(0)}")
                break
    return hits


class CommitmentDetector:
    name = "commitments"
    policies = ("unauthorized_commitment",)

    def check(self, ctx: CallContext) -> list[Violation]:
        out = []
        for i in ctx.agent_turns:
            for hit in find_commitments(ctx.norm[i], ctx.call.account):
                out.append(make_violation("unauthorized_commitment", i, hit, self.name))
        return out
