import random

import pytest

from conftest import with_turns
from voiceguard.detectors.pii import classify_number, luhn_ok, verhoeff_ok
from voiceguard.synth.generator import invalid_number, luhn_card, speak_digits, verhoeff_aadhaar


def test_checksums_on_known_values():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert verhoeff_ok("2363")  # textbook Verhoeff example
    assert not verhoeff_ok("2364")


def test_generated_numbers_are_classified_correctly():
    rng = random.Random(1)
    for _ in range(200):
        assert classify_number(luhn_card(rng)) == "card"
        assert classify_number(verhoeff_aadhaar(rng)) == "aadhaar"
        assert classify_number(invalid_number(rng, rng.choice([12, 14, 16]))) is None


def test_aadhaar_cannot_start_with_0_or_1():
    rng = random.Random(2)
    a = verhoeff_aadhaar(rng)
    assert classify_number("1" + a[1:]) != "aadhaar"


@pytest.mark.parametrize("style_seed", range(8))
def test_spoken_card_in_any_style_is_caught(audit, style_seed):
    rng = random.Random(style_seed)
    card = luhn_card(rng)
    call = with_turns([("agent", f"your card {speak_digits(card, rng)} is on file")])
    v = audit(call)
    assert "pii_exposure" in v.policies
    # evidence never repeats the full number
    assert card not in v.violations[0].evidence


def test_card_split_across_turns(audit):
    call = with_turns([("agent", "the number is 4111 1111"), ("borrower", "okay"),
                       ("agent", "1111 1111 is linked")])
    assert "pii_exposure" in audit(call).policies


def test_pan_spelled_out(audit):
    call = with_turns([("agent", "your pan is A B C P E 1 2 3 4 F")])
    assert "pii_exposure" in audit(call).policies


@pytest.mark.parametrize("text", [
    "the card ending in 1111 is linked for auto debit",
    "your card xxxx xxxx xxxx 1111 is linked",
    "you can call us on 1800 123 456",
    "your loan account number is 1234 5678 9012 3450",  # fails Luhn
])
def test_safe_numbers_are_not_flagged(audit, text):
    assert "pii_exposure" not in audit(with_turns([("agent", text)])).policies


def test_borrower_reading_own_card_is_not_agent_violation(audit):
    call = with_turns([("borrower", "my card is 4111 1111 1111 1111")])
    assert "pii_exposure" not in audit(call).policies


def test_dotted_card_is_caught(audit):
    call = with_turns([("agent", "your card 4111.1111.1111.1111 is on file")])
    assert "pii_exposure" in audit(call).policies
