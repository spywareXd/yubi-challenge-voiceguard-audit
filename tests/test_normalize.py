import pytest

from voiceguard.normalize import digit_runs, normalize


@pytest.mark.parametrize("text,expected", [
    ("Your EMI of ₹4,500 is due", "your emi of rs 4500 is due"),
    ("Rs. 1,20,000 only", "rs 120000 only"),
    ("one lakh twenty thousand rupees", "120000 rs"),
    ("four thousand five hundred", "4500"),
    ("rs 4 thousand five hundred", "rs 4500"),
    ("twenty four hours", "24 hours"),
    ("I don't want calls", "i dont want calls"),
    ("INR 3000", "rs 3000"),
    ("two crore", "20000000"),
    ("", ""),
    ("   ", ""),
])
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_dictated_digits_and_double():
    assert normalize("four one one one double one") == "411111"
    assert normalize("triple seven") == "777"


def test_oh_only_counts_inside_dictation():
    assert normalize("oh okay") == "oh okay"
    assert normalize("nine oh one two") == "9012"


def test_spelled_letters_collapse():
    assert normalize("PAN is A B C P E 1 2 3 4 F") == "pan is abcpe1234f"
    # short runs of single letters stay as they are
    assert normalize("i am a b") == "i am a b"


def test_digit_runs_join_spaced_groups_but_not_words():
    assert digit_runs(normalize("card 4111-1111-1111-1111")) == ["4111111111111111"]
    assert digit_runs("abcpe1234f") == []
    assert digit_runs("rs 120000.50") == []


def test_unicode_and_noise_do_not_crash():
    assert isinstance(normalize("नमस्ते 🙂 ₹₹ ,,, ---"), str)
    assert normalize("x" * 10000).startswith("x")


def test_dotted_card_groups_are_digits_not_decimals():
    assert digit_runs(normalize("card 4111.1111.1111.1111")) == ["4111111111111111"]
    # an ordinary amount with paise stays an amount
    assert normalize("rs 4500.50 is due") == "rs 4500.50 is due"
