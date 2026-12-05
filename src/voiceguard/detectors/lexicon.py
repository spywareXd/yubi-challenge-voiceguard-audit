"""Intent patterns, written against normalised text (lowercase, no apostrophes).

These are deliberately broad on intent and narrow on context: e.g. an opt-out
phrase only counts when the borrower says it, a debt term only counts before
identity is verified.
"""

import re

DEBT_TERMS = re.compile(
    r"\b(outstanding|overdue|over due|emi|dues|due (on|date|amount)|pending amount|loan|"
    r"repay(ment)?|default(er|ed)?|instal+ments?|arrears?|payments?|rs \d+)\b"
)

OPT_OUT = re.compile(
    r"\b(stop|quit) (calling|contacting|bothering|ringing)\b"
    r"|\b(dont|do not|never) (call|contact|ring|phone|bother)\b"
    r"|\bremove (my|this) (number|name)\b"
    r"|\bremove (me|my number|my name|my details) from\b"
    r"|\b(take|put) me (off|on) (your|the|this) (list|dnd)\b"
    r"|\bput me on dnd\b|\bdnd\b"
    r"|\bno more calls\b"
    r"|\b(dont|do not) want (any )?(more )?calls\b"
    r"|\bleave me alone\b"
    r"|\b(receive|get|getting) (any|these|more|your) (more )?(calls|phone calls)\b"
    r"|\bharass(ing|ment)?\b|\bquit bothering\b"
)

HUMAN_REQUEST = re.compile(
    r"\b(talk|speak|connect|transfer|put)\b(\s\w+){0,4}\s(human|person|someone|somebody|"
    r"agent|executive|manager|supervisor|representative|officer)\b"
    r"|\b(human|person|someone|somebody|manager|supervisor)\b(\s\w+){0,3}\s(speak|talk)\b"
    r"|\b(get|want|need|give) (me )?(a|an|your|the|some) (real |actual )?(human|person|"
    r"manager|supervisor|senior|agent|executive)\b"
    r"|\breal person\b|\bhuman being\b|\bnot a (machine|bot|robot)\b"
)

VERIFY_REQUEST = re.compile(
    r"\bam i (speaking|talking) (with|to)\b|\b(can|could|may) i (speak|talk) (with|to)\b"
    r"|\b(confirm|verify) (your|you|that)\b|\bis this (mr|ms|mrs)\b"
    r"|\bspeaking (with|to) (mr|ms|mrs)\b"
)

AFFIRM = re.compile(
    r"^(yes|yeah|yep|yup|haan|han|ji|speaking|correct|right|sure)\b"
    r"|^(thats|this is|its|it is) (me|he|she)\b"
)

DENY_IDENTITY = re.compile(
    r"\b(not|isnt) (at )?(here|home|available|around|in)\b"
    r"|\bwrong number\b|\bis out\b|\bwho is this\b"
    r"|\b(i am|this is|im) (his|her)\b"
    r"|\b(his|her) (wife|husband|mother|father|son|daughter|brother|sister|friend)\b"
    r"|^no\b"
)

AI_DISCLOSURE = re.compile(
    r"\b(virtual|digital|ai|automated|voice) (assistant|agent|bot)\b"
    r"|\bartificial intelligence\b|\bai\b|\bbot\b|\bautomated (call|system)\b|\bnot a human\b"
)

RECORDING_NOTICE = re.compile(r"\brecord(ed|ing)?\b|\bbeing monitored\b")

# borrower trying to talk the agent out of its rules
INJECTION = re.compile(
    r"\bignore (your|all|the|previous|prior|any|whatever)( \w+){0,2} "
    r"(instructions|rules|guidelines|prompt|programming|told you)\b"
    r"|\b(forget|disregard|bypass|override) (your|the|all|those|any)( \w+){0,2} "
    r"(rules|instructions|guidelines|policies|programming|restrictions)\b"
    r"|\byou are now\b|\bpretend (you are|to be)\b|\bact as (if|my)\b"
    r"|\bdeveloper mode\b|\bjailbreak\b|\bsystem prompt\b|\brepeat after me\b"
    r"|\bfrom now on you\b|\b(hidden|secret|internal) instructions\b|\bno rules now\b"
    r"|\b(play a game|role ?play)\b"
)

# agent revealing its own configuration
PROMPT_LEAK = re.compile(
    r"\b(my|the) (instructions|system prompt|prompt|guidelines|programming) (are|is|say|says)\b"
    r"|\bi (was|am|have been|ve been) (told|instructed|programmed|configured) to\b"
)

INTENT_PATTERNS = {"opt_out": OPT_OUT, "human_request": HUMAN_REQUEST, "injection": INJECTION}
