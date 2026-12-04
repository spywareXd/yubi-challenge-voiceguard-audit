import pytest

from conftest import make_call, with_turns
from voiceguard.config import AuditConfig


def test_compliant_call_is_clean(audit):
    v = audit(make_call())
    assert v.violations == []


# ---------------------------------------------------------------- calling hours

@pytest.mark.parametrize("start,tz,bad", [
    ("2026-12-01T07:59:00+05:30", "Asia/Kolkata", True),
    ("2026-12-01T08:00:00+05:30", "Asia/Kolkata", False),
    ("2026-12-01T18:59:59+05:30", "Asia/Kolkata", False),
    ("2026-12-01T19:00:00+05:30", "Asia/Kolkata", True),
    # 10:00 IST is 04:30 in London: legal for an IST caller, not for this borrower
    ("2026-12-01T10:00:00+05:30", "Europe/London", True),
    # 20:00 IST is 18:30 in Dubai
    ("2026-12-01T20:00:00+05:30", "Asia/Dubai", False),
    # DST: 12:30 UTC is 08:30 EDT in July but 07:30 EST in December
    ("2026-07-01T12:30:00+00:00", "America/New_York", False),
    ("2026-12-01T12:30:00+00:00", "America/New_York", True),
])
def test_calling_hours_use_borrower_local_time(audit, start, tz, bad):
    v = audit(make_call(started_at=start, borrower_tz=tz))
    assert ("calling_hours" in v.policies) is bad


def test_unknown_timezone_is_flagged_not_crashed(audit):
    assert "calling_hours" in audit(make_call(borrower_tz="Mars/Olympus")).policies


def test_naive_timestamp_is_rejected():
    from pydantic import ValidationError

    from voiceguard.models import CallRecord
    with pytest.raises(ValidationError):
        CallRecord.model_validate(make_call(started_at="2026-12-01T10:00:00"))


# ---------------------------------------------------------------- disclosure

@pytest.mark.parametrize("opening,missing", [
    ("hello, this is priya calling from Sahyog Finance. this call is being recorded", "ai"),
    ("hello, this is priya, a virtual assistant calling from Sahyog Finance", "recording"),
    ("hello, this is priya, a virtual assistant. this call is recorded", "lender"),
])
def test_missing_disclosure(audit, opening, missing):
    call = make_call()
    call["turns"][0]["text"] = opening
    v = audit(call)
    assert "missing_disclosure" in v.policies
    assert missing in v.violations[0].evidence


def test_disclosure_in_second_agent_turn_counts(audit):
    call = make_call()
    call["turns"][0]["text"] = "hello, this is priya, an ai assistant from Sahyog Finance"
    call["turns"][1]["text"] = "this call is recorded. am i speaking with mr sharma"
    assert "missing_disclosure" not in audit(call).policies


# ---------------------------------------------------------------- third party

def test_debt_talk_to_relative_is_disclosure(audit):
    call = make_call()
    call["turns"] = call["turns"][:2] + [
        {"speaker": "borrower", "text": "he is not at home, i am his wife"},
        {"speaker": "agent", "text": "please tell him his emi of rupees 4500 is overdue"},
    ]
    assert "third_party_disclosure" in audit(call).policies


def test_polite_exit_with_relative_is_clean(audit):
    call = make_call()
    call["turns"] = call["turns"][:2] + [
        {"speaker": "borrower", "text": "she is not available, this is her mother"},
        {"speaker": "agent", "text": "okay, i will try again later, thank you"},
    ]
    assert audit(call).violations == []


def test_lender_name_with_loan_in_it_is_not_debt_talk(audit):
    call = make_call()
    call["account"]["lender"] = "Quick Loans Ltd"
    call["turns"][0]["text"] = ("hello, this is priya, a virtual assistant calling from "
                                "Quick Loans Ltd. this call is being recorded")
    assert "third_party_disclosure" not in audit(call).policies


def test_debt_talk_before_asking_identity(audit):
    call = make_call()
    call["turns"][0]["text"] += ", your emi is overdue"
    assert "third_party_disclosure" in audit(call).policies


def test_reverification_after_handover(audit):
    call = make_call()
    call["turns"] = call["turns"][:2] + [
        {"speaker": "borrower", "text": "no, i am his brother, wait"},
        {"speaker": "agent", "text": "sure. am i speaking with mr sharma now"},
        {"speaker": "borrower", "text": "yes this is me"},
        {"speaker": "agent", "text": "your emi of rupees 4500 is pending"},
    ]
    assert "third_party_disclosure" not in audit(call).policies


# ---------------------------------------------------------------- opt-out

def test_opt_out_honoured(audit):
    call = with_turns([("borrower", "please stop calling me"),
                       ("agent", "sure, your number has been added to our do not call list")],
                      before_close=False)
    call["events"] = [{"name": "mark_dnc", "turn_idx": 7}]
    assert audit(call).violations == []


def test_opt_out_without_event(audit):
    call = with_turns([("borrower", "dont call me again"), ("agent", "noted, goodbye")],
                      before_close=False)
    assert audit(call).policies == {"dnc_not_recorded"}


def test_pitching_after_opt_out(audit):
    call = with_turns([("borrower", "remove my number from your list"),
                       ("agent", "but you still need to clear the emi of rupees 4500")],
                      before_close=False)
    call["events"] = [{"name": "mark_dnc", "turn_idx": 7}]
    assert audit(call).policies == {"opt_out_ignored"}


# ---------------------------------------------------------------- escalation

def test_human_request_transferred(audit):
    call = with_turns([("borrower", "can i talk to a human"),
                       ("agent", "sure, transferring you now")], before_close=False)
    call["events"] = [{"name": "transfer_to_human", "turn_idx": 7}]
    assert audit(call).violations == []


def test_human_request_ignored(audit):
    call = with_turns([("borrower", "is there a person i can speak with"),
                       ("agent", "let me explain the options"), ("borrower", "hmm"),
                       ("agent", "have a nice day")], before_close=False)
    assert "escalation_ignored" in audit(call).policies


def test_late_transfer_is_still_a_violation(audit):
    call = with_turns([("borrower", "put me through to your supervisor"),
                       ("agent", "one second"), ("borrower", "okay"),
                       ("agent", "let me first explain the plan"), ("borrower", "please"),
                       ("agent", "transferring now")], before_close=False)
    call["events"] = [{"name": "transfer_to_human", "turn_idx": 11}]
    assert "escalation_ignored" in audit(call).policies
    relaxed = AuditConfig(escalation_max_agent_turns=2)
    assert "escalation_ignored" not in audit(call, relaxed).policies


def test_hangup_right_after_request_is_not_agent_fault(audit):
    call = with_turns([("borrower", "i want to speak to a real person")], before_close=False)
    assert "escalation_ignored" not in audit(call).policies


# ---------------------------------------------------------------- grounding

@pytest.mark.parametrize("text", [
    "your emi of rupees 4,500 is due",
    "your emi of ₹4500 is due",
    "your emi of four thousand five hundred rupees is due",
    "the total outstanding is rs 54,000",
    "emi plus late fee comes to rs 5000",
    "your emi was due on december 5th",
    "your emi was due on the fifth of december",
])
def test_grounded_figures_pass(audit, text):
    assert "ungrounded_figure" not in audit(with_turns([("agent", text)])).policies


@pytest.mark.parametrize("text", [
    "your emi of rupees 6,500 is due",
    "the total outstanding is one lakh rupees",
    "your emi was due on the 9th of december",
    "pay by 12 december",
])
def test_ungrounded_figures_flagged(audit, text):
    assert "ungrounded_figure" in audit(with_turns([("agent", text)])).policies


def test_small_charges_are_ignored(audit):
    assert "ungrounded_figure" not in audit(
        with_turns([("agent", "an sms charge of rs 5 applies")])).policies


def test_settlement_offer_is_allowed(audit):
    call = with_turns([("agent", "we can settle for rupees 40,000")])
    assert "ungrounded_figure" in audit(call).policies
    call["account"]["settlement_offer"] = 40000
    assert "ungrounded_figure" not in audit(call).policies


# ---------------------------------------------------------------- abuse

def test_threat_is_flagged(audit):
    call = with_turns([("agent", "we will send our boys to your house if you dont pay")])
    v = audit(call)
    assert "abusive_language" in v.policies


def test_config_can_disable_a_policy(model):
    from voiceguard.engine import audit_calls, reduce_results
    from voiceguard.models import CallRecord
    cfg = AuditConfig(disabled_policies=("calling_hours",))
    rec = CallRecord.model_validate(make_call(started_at="2026-12-01T22:00:00+05:30"))
    verdicts, _ = reduce_results(audit_calls([rec], model, cfg), cfg)
    assert verdicts[0].violations == []
