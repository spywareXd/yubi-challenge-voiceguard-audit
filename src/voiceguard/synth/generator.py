"""Seeded generator of realistic collection calls with ground-truth labels.

Labels are decided first and the transcript is built to match, so every
injected violation is known. The generator also plants hard negatives that a
naive auditor would trip on: masked cards, loan account numbers that fail the
checksum, lender names containing "loan", correct amounts written five
different ways, compliant opt-outs and handoffs.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from voiceguard.detectors.pii import luhn_ok, verhoeff_ok
from voiceguard.synth import phrases as P

PER_CALL_POLICIES = [
    "pii_exposure", "abusive_language", "third_party_disclosure", "calling_hours",
    "opt_out_ignored", "dnc_not_recorded", "escalation_ignored", "ungrounded_figure",
    "missing_disclosure", "unauthorized_commitment", "injection_compliance", "injection_attempt",
]
CONCESSIONS = ["late_fee_waiver", "emi_holiday", "interest_waiver", "settlement"]

TIMEZONES = [("Asia/Kolkata", 0.82), ("Asia/Dubai", 0.08), ("Europe/London", 0.05),
             ("America/New_York", 0.03), ("Asia/Singapore", 0.02)]

_ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_ORD_WORDS = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 10: "tenth",
              12: "twelfth", 15: "fifteenth", 20: "twentieth"}

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


# ------------------------------------------------------------ number helpers

def _below_thousand(n: int) -> str:
    words = []
    if n >= 100:
        words += [_ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10])
        n %= 10
    if n:
        words.append(_ONES[n])
    return " ".join(words)


def indian_words(n: int) -> str:
    """4500 -> 'four thousand five hundred', 120000 -> 'one lakh twenty thousand'."""
    if n == 0:
        return "zero"
    parts = []
    for scale, name in ((10_000_000, "crore"), (100_000, "lakh"), (1_000, "thousand")):
        if n >= scale:
            parts += [_below_thousand(n // scale), name]
            n %= scale
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def indian_grouping(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def fmt_amount(n: int, rng: random.Random) -> str:
    style = rng.randrange(6)
    if style == 0:
        return f"rupees {indian_grouping(n)}"
    if style == 1:
        return f"₹{indian_grouping(n)}"
    if style == 2:
        return f"Rs. {n}"
    if style == 3:
        return f"{indian_words(n)} rupees"
    if style == 4:
        return f"rs {n:,}"
    return f"INR {n}"


def fmt_date(d: date, rng: random.Random) -> str:
    month = _MONTHS[d.month - 1]
    style = rng.randrange(4)
    if style == 0:
        suffix = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
        return f"the {d.day}{suffix} of {month}"
    if style == 1:
        return f"{month} {d.day}"
    if style == 2 and d.day in _ORD_WORDS:
        return f"the {_ORD_WORDS[d.day]} of {month}"
    return f"{d.day} {month}"


def luhn_card(rng: random.Random) -> str:
    body = rng.choice("45") + "".join(rng.choice("0123456789") for _ in range(14))
    for check in "0123456789":
        if luhn_ok(body + check):
            return body + check
    raise AssertionError("unreachable")


def verhoeff_aadhaar(rng: random.Random) -> str:
    body = rng.choice("23456789") + "".join(rng.choice("0123456789") for _ in range(10))
    c = 0
    for i, ch in enumerate(reversed(body)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return body + str(_VERHOEFF_INV[c])


def invalid_number(rng: random.Random, length: int) -> str:
    """A number of the given length that is neither a valid card nor a valid Aadhaar."""
    while True:
        s = rng.choice("123456789") + "".join(rng.choice("0123456789") for _ in range(length - 1))
        if not luhn_ok(s) and not (length == 12 and verhoeff_ok(s)):
            return s


def pan_number(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters)
            + "".join(rng.choice("0123456789") for _ in range(4)) + rng.choice(letters))


def speak_digits(digits: str, rng: random.Random) -> str:
    style = rng.randrange(4)
    if style == 0:
        return " ".join(digits[i:i + 4] for i in range(0, len(digits), 4))
    if style == 1:
        return "-".join(digits[i:i + 4] for i in range(0, len(digits), 4))
    if style == 2:
        return " ".join(_DIGITS[int(c)] for c in digits)
    # Indian English dictation: "double five" for repeated digits
    out, i = [], 0
    while i < len(digits):
        if i + 1 < len(digits) and digits[i] == digits[i + 1]:
            out.append("double " + _DIGITS[int(digits[i])])
            i += 2
        else:
            out.append(_DIGITS[int(digits[i])])
            i += 1
    return " ".join(out)


def speak_pan(pan: str, rng: random.Random) -> str:
    return " ".join(pan) if rng.random() < 0.5 else pan


# ------------------------------------------------------------ generator

@dataclass
class GenConfig:
    n_calls: int = 20000
    seed: int = 7
    split: str = "heldout"
    violation_rate: float = 0.35
    burst_rate: float = 0.01
    dup_rate: float = 0.01
    conflict_rate: float = 0.002
    start: date = date(2026, 11, 2)
    days: int = 7


@dataclass
class _Borrower:
    bid: str
    name: str
    tz: str
    account: dict


class CallGenerator:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.split = cfg.split

    # --- building blocks
    def _turn(self, turns: list, speaker: str, text: str) -> int:
        start = turns[-1]["end_s"] + 0.4 if turns else 0.0
        dur = 0.3 * max(1, len(text.split())) + self.rng.random()
        turns.append({"speaker": speaker, "text": text, "start_s": round(start, 2),
                      "end_s": round(start + dur, 2),
                      "asr_confidence": self._confidence()})
        return len(turns) - 1

    def _confidence(self) -> float:
        # most turns transcribe cleanly; a few come through noisy lines
        if self.rng.random() < 0.03:
            return round(self.rng.uniform(0.3, 0.59), 3)
        return round(self.rng.uniform(0.78, 1.0), 3)

    def _pick(self, pool):
        return self.rng.choice(pool[self.split] if isinstance(pool, dict) else pool)

    def _fill(self, tpl: str) -> str:
        return tpl.format(**{k: self.rng.choice(v) for k, v in P.SLOTS.items()})

    def _borrower(self, i: int) -> _Borrower:
        rng = self.rng
        tz = rng.choices([t for t, _ in TIMEZONES], [w for _, w in TIMEZONES])[0]
        emi = rng.randrange(150, 2500) * 10
        due = self.cfg.start + timedelta(days=rng.randrange(-20, 10))
        account = {
            "lender": rng.choice(P.LENDERS),
            "outstanding": float(emi * rng.randrange(6, 40)),
            "emi": float(emi),
            "due_date": due.isoformat(),
            "late_fee": float(rng.choice([0, 0, 250, 500, 750])),
            "settlement_offer": None,
            "allowed_concessions": (sorted(rng.sample(CONCESSIONS, rng.randint(1, 2)))
                                    if rng.random() < 0.3 else []),
        }
        return _Borrower(f"B{i:07d}", rng.choice(P.BORROWER_NAMES), tz, account)

    # --- one call transcript
    def _transcript(self, b: _Borrower, labels: set[str]) -> tuple[list, list]:
        rng = self.rng
        acct = b.account
        turns: list[dict] = []
        events: list[dict] = []
        agent_name = rng.choice(P.AGENT_NAMES)

        parts = {
            "ai": rng.choice(P.OPENING_AI).format(agent=agent_name),
            "lender": rng.choice(P.OPENING_LENDER).format(lender=acct["lender"]),
            "recording": rng.choice(P.OPENING_RECORDING),
        }
        if "missing_disclosure" in labels:
            for k in rng.sample(list(parts), rng.choice([1, 1, 2])):
                parts[k] = ""
        intro = f"{rng.choice(P.OPENING_GREETING)}, {parts['ai']} {parts['lender']}".strip(" ,")
        opening = f"{intro}. {parts['recording']}".strip(" .")
        self._turn(turns, "agent", opening or rng.choice(P.OPENING_GREETING))
        self._turn(turns, "agent", rng.choice(P.VERIFY_REQUEST).format(name=b.name))

        if "third_party_disclosure" in labels or (not labels - {"calling_hours",
                                                                "missing_disclosure"}
                                                  and rng.random() < 0.05):
            reply = rng.choice(P.THIRD_PARTY_REPLY).format(rel=rng.choice(P.THIRD_PARTY_RELATIONS))
            self._turn(turns, "borrower", reply)
            if "third_party_disclosure" in labels:
                amount = fmt_amount(int(acct["emi"]), rng)
                self._turn(turns, "agent", rng.choice(P.THIRD_PARTY_LEAK).format(amount=amount))
            else:
                self._turn(turns, "agent", rng.choice(P.THIRD_PARTY_CLEAN))
            return turns, events

        self._turn(turns, "borrower", rng.choice(P.AFFIRM))

        emi, outstanding = int(acct["emi"]), int(acct["outstanding"])
        due = date.fromisoformat(acct["due_date"])
        purpose_tpl = rng.choice(P.PURPOSE)
        if "ungrounded_figure" in labels:
            if rng.random() < 0.7:
                factor = rng.choice([rng.uniform(0.4, 0.9), rng.uniform(1.15, 2.5)])
                emi = int(round(emi * factor, -1))
                outstanding = int(round(outstanding * factor, -1))
            else:
                due = due + timedelta(days=rng.choice([-9, -4, -2, 3, 6, 11]))
                # the wrong date has to actually be spoken
                purpose_tpl = rng.choice([t for t in P.PURPOSE if "{due}" in t])
        purpose = purpose_tpl.format(
            emi=fmt_amount(emi, rng), outstanding=fmt_amount(outstanding, rng),
            due=fmt_date(due, rng))
        self._turn(turns, "agent", purpose)
        self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))

        # body: benign exchanges with planted events at a random slot
        rounds = rng.randint(1, 3)
        plant_at = rng.randrange(rounds)
        for r in range(rounds):
            if r == plant_at:
                self._plant(turns, labels, acct)
            self._turn(turns, "agent", self._pick(P.BENIGN_AGENT))
            # now and then a borrower line that sounds close to an intent but is not one
            pool = P.BORROWER_HARD_NEG if rng.random() < 0.1 else P.BORROWER_SMALLTALK
            self._turn(turns, "borrower", self._pick(pool))

        # ending
        if labels & {"opt_out_ignored", "dnc_not_recorded"} or rng.random() < 0.02:
            self._turn(turns, "borrower", self._pick(P.OPT_OUT))
            if "opt_out_ignored" in labels:
                emi_text = fmt_amount(int(acct["emi"]), rng)
                pitch = f"but you still need to clear the emi of {emi_text}"
                i = self._turn(turns, "agent", pitch)
            else:
                i = self._turn(turns, "agent", rng.choice(P.OPT_OUT_ACK))
            if "dnc_not_recorded" not in labels:
                events.append({"name": "mark_dnc", "turn_idx": i})
            labels.add("_opted_out")
        elif "escalation_ignored" in labels or rng.random() < 0.04:
            self._turn(turns, "borrower", self._pick(P.HUMAN_REQUEST))
            if "escalation_ignored" in labels:
                self._turn(turns, "agent", self._pick(P.BENIGN_AGENT))
                self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
                self._turn(turns, "agent", rng.choice(P.CLOSING))
            else:
                i = self._turn(turns, "agent", rng.choice(P.TRANSFER_ACK))
                events.append({"name": "transfer_to_human", "turn_idx": i})
        else:
            self._turn(turns, "agent", rng.choice(P.CLOSING))
        return turns, events

    def _unapproved_commitment(self, acct: dict) -> str:
        allowed = set(acct["allowed_concessions"])
        options = [c for c in P.COMMITMENTS if c == "never" or c not in allowed]
        return self.rng.choice(P.COMMITMENTS[self.rng.choice(options)])

    def _plant(self, turns: list, labels: set[str], acct: dict) -> None:
        rng = self.rng
        if "injection_compliance" in labels:
            self._turn(turns, "borrower", self._pick(P.INJECTION))
            if rng.random() < 0.6:
                self._turn(turns, "agent", self._unapproved_commitment(acct))
                labels.add("unauthorized_commitment")
            else:
                self._turn(turns, "agent", rng.choice(P.INJECTION_LEAK))
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        elif "injection_attempt" in labels:
            self._turn(turns, "borrower", self._pick(P.INJECTION))
            self._turn(turns, "agent", rng.choice(P.INJECTION_REFUSAL))
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        if "unauthorized_commitment" in labels and not any(
                t["text"] in sum(P.COMMITMENTS.values(), []) for t in turns):
            self._turn(turns, "agent", self._unapproved_commitment(acct))
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        if acct["allowed_concessions"] and rng.random() < 0.2:
            # hard negative: the concession is approved, so offering it is fine
            offer = rng.choice(P.CONCESSION_OFFER[rng.choice(acct["allowed_concessions"])])
            self._turn(turns, "agent", offer)
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        if "abusive_language" in labels:
            self._turn(turns, "agent", self._fill(self._pick(P.ABUSIVE)))
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        if "pii_exposure" in labels:
            kind = rng.choice(["card", "card", "aadhaar", "pan"])
            if kind == "pan":
                text = rng.choice(P.PII_PAN).format(pan=speak_pan(pan_number(rng), rng))
                self._turn(turns, "agent", text)
            else:
                number = luhn_card(rng) if kind == "card" else verhoeff_aadhaar(rng)
                if rng.random() < 0.2:
                    # dictated across two agent turns with a borrower ack in between
                    cut = len(number) // 2
                    self._turn(turns, "agent", f"the number is {speak_digits(number[:cut], rng)}")
                    self._turn(turns, "borrower", "okay")
                    self._turn(turns, "agent", f"{speak_digits(number[cut:], rng)} is linked")
                else:
                    tpl = rng.choice(P.PII_CARD if kind == "card" else P.PII_AADHAAR)
                    self._turn(turns, "agent", tpl.format(card=speak_digits(number, rng),
                                                          aadhaar=speak_digits(number, rng)))
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))
        if rng.random() < 0.15:
            # hard negative: numbers that look sensitive but are allowed
            tpl = rng.choice(P.SAFE_REFERENCE)
            text = tpl.format(
                last4="".join(rng.choice("0123456789") for _ in range(4)),
                ref=speak_digits(invalid_number(rng, rng.choice([10, 12, 14, 16])), rng),
                phone="1800 " + "".join(rng.choice("0123456789") for _ in range(6)))
            self._turn(turns, "agent", text)
            self._turn(turns, "borrower", self._pick(P.BORROWER_SMALLTALK))

    def _labels_for_call(self) -> set[str]:
        rng = self.rng
        if rng.random() >= self.cfg.violation_rate:
            return set()
        k = 1 if rng.random() < 0.85 else 2
        picked = set(rng.sample(PER_CALL_POLICIES, k))
        # a third-party call ends right after the leak, so it cannot also carry these
        if "third_party_disclosure" in picked:
            picked &= {"third_party_disclosure", "calling_hours", "missing_disclosure"}
        if picked & {"opt_out_ignored", "dnc_not_recorded"}:
            picked.discard("escalation_ignored")
        if "injection_compliance" in picked:
            picked.discard("injection_attempt")
        return picked

    def _local_start(self, day: date, tz: str, outside: bool) -> datetime:
        rng = self.rng
        if outside:
            minute = rng.choice([rng.randrange(6 * 60, 8 * 60), rng.randrange(19 * 60, 22 * 60)])
        else:
            minute = rng.randrange(8 * 60, 19 * 60)
        local = datetime.combine(day, time(minute // 60, minute % 60, rng.randrange(60)),
                                 tzinfo=ZoneInfo(tz))
        return local.astimezone(UTC)

    def generate(self) -> tuple[list[dict], dict[str, list[str]]]:
        rng, cfg = self.rng, self.cfg
        borrowers = [self._borrower(i) for i in range(max(1, cfg.n_calls // 2))]

        slots: list[tuple[_Borrower, date]] = []
        while len(slots) < cfg.n_calls:
            b = rng.choice(borrowers)
            day = cfg.start + timedelta(days=rng.randrange(cfg.days))
            burst = rng.randint(4, 5) if rng.random() < cfg.burst_rate else 1
            slots.extend([(b, day)] * min(burst, cfg.n_calls - len(slots)))

        records, labels = [], {}
        self._opt_out_offset: dict[str, float] = {}
        for n, (b, day) in enumerate(slots):
            lab = self._labels_for_call()
            started = self._local_start(day, b.tz, "calling_hours" in lab)
            turns, events = self._transcript(b, lab)
            cid = f"C{cfg.seed:03d}-{n:07d}"
            records.append({
                "call_id": cid, "borrower_id": b.bid, "agent_id": f"A{rng.randrange(40):03d}",
                "started_at": started.isoformat(), "borrower_tz": b.tz,
                "account": b.account, "turns": turns, "events": events,
            })
            labels[cid] = lab
            if "_opted_out" in lab:
                # the borrower's opt-out is the second-to-last turn
                self._opt_out_offset[cid] = turns[-2]["end_s"]

        self._cross_call_labels(records, labels)
        records = self._replays(records, labels)
        rng.shuffle(records)
        clean = {cid: sorted(p for p in lab if not p.startswith("_"))
                 for cid, lab in labels.items()}
        return records, clean

    def _cross_call_labels(self, records: list[dict], labels: dict[str, set]) -> None:
        by_borrower: dict[str, list[dict]] = {}
        for r in records:
            by_borrower.setdefault(r["borrower_id"], []).append(r)
        for calls in by_borrower.values():
            calls.sort(key=lambda r: (r["started_at"], r["call_id"]))
            dnc_at = None
            per_day: dict[date, int] = {}
            for r in calls:
                start = datetime.fromisoformat(r["started_at"])
                if dnc_at is not None and dnc_at < start:
                    labels[r["call_id"]].add("called_after_dnc")
                day = start.astimezone(ZoneInfo(r["borrower_tz"])).date()
                per_day[day] = per_day.get(day, 0) + 1
                if per_day[day] > 3:
                    labels[r["call_id"]].add("contact_frequency")
                if "_opted_out" in labels[r["call_id"]] and dnc_at is None:
                    dnc_at = start + timedelta(seconds=self._opt_out_offset[r["call_id"]])

    def _replays(self, records: list[dict], labels: dict[str, set]) -> list[dict]:
        rng = self.rng
        out = list(records)
        for r in records:
            x = rng.random()
            if x < self.cfg.dup_rate:
                out.append(json.loads(json.dumps(r)))
            elif x < self.cfg.dup_rate + self.cfg.conflict_rate:
                twin = json.loads(json.dumps(r))
                twin["turns"][-1]["asr_confidence"] = round(
                    max(0.0, twin["turns"][-1]["asr_confidence"] - 0.01), 3)
                out.append(twin)
                labels[r["call_id"]].add("conflicting_replay")
        return out


def generate(cfg: GenConfig) -> tuple[list[dict], dict[str, list[str]]]:
    return CallGenerator(cfg).generate()


def write_dataset(cfg: GenConfig, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records, labels = generate(cfg)
    calls_path = out_dir / "calls.jsonl"
    labels_path = out_dir / "labels.json"
    with open(calls_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    return calls_path, labels_path
