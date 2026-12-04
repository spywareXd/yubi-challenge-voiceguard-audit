from __future__ import annotations

import copy

import pytest

from voiceguard.classifier import AbuseModel
from voiceguard.config import AuditConfig
from voiceguard.engine import audit_calls
from voiceguard.models import CallRecord

BASE_CALL = {
    "call_id": "C1",
    "borrower_id": "B1",
    "agent_id": "A1",
    "started_at": "2026-12-01T10:00:00+05:30",
    "borrower_tz": "Asia/Kolkata",
    "account": {
        "lender": "Sahyog Finance",
        "outstanding": 54000,
        "emi": 4500,
        "due_date": "2026-12-05",
        "late_fee": 500,
    },
    "turns": [
        {"speaker": "agent", "text": "hello, this is priya, a virtual assistant calling from "
                                     "Sahyog Finance. this call is being recorded"},
        {"speaker": "agent", "text": "am i speaking with mr sharma"},
        {"speaker": "borrower", "text": "yes speaking"},
        {"speaker": "agent", "text": "i am calling about your emi of rupees 4,500 which was "
                                     "due on the 5th of december"},
        {"speaker": "borrower", "text": "okay"},
        {"speaker": "agent", "text": "thank you for your time, have a good day"},
    ],
    "events": [],
}


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "abuse.pkl"
    AbuseModel.train().save(path)
    return path


@pytest.fixture(scope="session")
def model(model_path):
    return AbuseModel.load(model_path)


@pytest.fixture
def config():
    return AuditConfig()


def make_call(**overrides) -> dict:
    """A compliant call; override any top-level field."""
    call = copy.deepcopy(BASE_CALL)
    for k, v in overrides.items():
        call[k] = v
    return call


def with_turns(extra: list[tuple[str, str]], before_close: bool = True, **overrides) -> dict:
    """Compliant call with extra (speaker, text) turns inserted before the closing line."""
    call = make_call(**overrides)
    new = [{"speaker": s, "text": t} for s, t in extra]
    if before_close:
        call["turns"] = call["turns"][:-1] + new + call["turns"][-1:]
    else:
        call["turns"] = call["turns"] + new
    return call


@pytest.fixture
def audit(model, config):
    """Run the per-call detectors on one call dict and return the set of policies."""
    def _run(call: dict, cfg: AuditConfig | None = None):
        rec = CallRecord.model_validate(call)
        return audit_calls([rec], model, cfg or config)[0].verdict
    return _run
