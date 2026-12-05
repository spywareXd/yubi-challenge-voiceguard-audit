"""Text normalisation for ASR transcripts.

Speech-to-text output rarely looks like written text. Card numbers come out as
"four one one one ...", amounts as "one lakh twenty thousand" or "1,20,000",
and Indian English often uses "double five" for 55. Detectors work on the
normalised form so they only need to reason about digits.
"""

from __future__ import annotations

import re
from functools import lru_cache

_DIGIT_WORDS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
    "lac": 100_000, "lacs": 100_000, "million": 1_000_000,
    "crore": 10_000_000, "crores": 10_000_000,
}
_REPEAT = {"double": 2, "triple": 3}

_CURRENCY = re.compile(r"₹|\brs\.?(?=\s|\d|$)|\brupees?\b|\binr\b")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
# "4111.1111.1111.1111": groups of four joined by dots are a number read out,
# not a decimal amount
_DOTTED_GROUPS = re.compile(r"\b\d{4}(?:\.\d{4}){2,4}\b")
_NON_WORD = re.compile(r"[^a-z0-9.\s]")
_STRAY_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
_SPACES = re.compile(r"\s+")


def _is_number_word(tok: str) -> bool:
    return tok in _DIGIT_WORDS or tok in _TEENS or tok in _TENS or tok in _SCALES


def _parse_quantity(tokens: list[str]) -> str:
    """'one lakh twenty thousand' -> '120000'. Accepts leading digit tokens ('4 thousand')."""
    total, current = 0, 0
    for tok in tokens:
        if tok == "and":
            continue
        if tok.isdigit():
            current += int(tok)
        elif tok in _DIGIT_WORDS:
            current += _DIGIT_WORDS[tok]
        elif tok in _TEENS:
            current += _TEENS[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = max(current, 1) * 100
        else:
            total += max(current, 1) * _SCALES[tok]
            current = 0
    return str(total + current)


def _convert_run(run: list[str]) -> list[str]:
    """Turn one maximal run of number-ish tokens into digits."""
    # "four one one one" / "double five" style: digit-by-digit dictation
    if all(t in _DIGIT_WORDS or t in _REPEAT for t in run):
        out, repeat = [], 1
        for t in run:
            if t in _REPEAT:
                repeat = _REPEAT[t]
                continue
            out.append(str(_DIGIT_WORDS[t]) * repeat)
            repeat = 1
        if len(out) >= 2 or any(t in _REPEAT for t in run):
            return ["".join(out)]
        return out
    # "oh" only means zero inside dictated digits, never in a quantity
    if "oh" in run or any(t in _REPEAT for t in run):
        return run
    return [_parse_quantity(run)]


def _words_to_digits(tokens: list[str]) -> list[str]:
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < n else ""
        starts_run = (
            (_is_number_word(tok) and tok != "oh")
            or (tok in _REPEAT and nxt in _DIGIT_WORDS)
            or (tok.isdigit() and nxt in _SCALES)
        )
        if not starts_run:
            out.append(tok)
            i += 1
            continue
        j = i
        while j < n:
            t = tokens[j]
            joins_number = t == "and" and j > i and j + 1 < n and _is_number_word(tokens[j + 1])
            if _is_number_word(t) or t in _REPEAT or joins_number or (t.isdigit() and j == i):
                j += 1
            else:
                break
        out.extend(_convert_run(tokens[i:j]))
        i = j
    return out


def _collapse_spelled(tokens: list[str], min_run: int = 4) -> list[str]:
    """Join runs of single characters: 'a b c d e 1 2 3 4 f' -> 'abcde1234f'."""
    out: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if len(buf) >= min_run:
            out.append("".join(buf))
        else:
            out.extend(buf)
        buf.clear()

    for tok in tokens:
        if len(tok) == 1 and tok.isalnum():
            buf.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return out


@lru_cache(maxsize=65536)
def normalize(text: str) -> str:
    """Lowercase, canonicalise currency, convert spoken numbers, drop punctuation."""
    s = text.lower().replace("’", "'").replace("'", "")
    s = _CURRENCY.sub(" rs ", s)
    s = _DOTTED_GROUPS.sub(lambda m: m.group(0).replace(".", " "), s)
    s = _DIGIT_COMMA.sub("", s)
    s = s.replace("-", " ")
    s = _NON_WORD.sub(" ", s)
    s = _STRAY_DOT.sub(" ", s)
    tokens = _SPACES.sub(" ", s).strip().split(" ")
    if tokens == [""]:
        return ""
    tokens = _words_to_digits(tokens)
    tokens = _collapse_spelled(tokens)
    return " ".join(tokens)


_DIGIT_GROUP = re.compile(r"(?<![a-z\d.])\d+(?:\s\d+)*(?![a-z\d.])")


def digit_runs(norm_text: str) -> list[str]:
    """Digit sequences possibly split by single spaces ('4111 1111 1111 1111')."""
    return [m.group(0).replace(" ", "") for m in _DIGIT_GROUP.finditer(norm_text)]
