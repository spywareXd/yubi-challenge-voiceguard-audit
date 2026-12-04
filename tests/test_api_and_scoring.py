from fastapi.testclient import TestClient

from conftest import make_call
from voiceguard.api import create_app
from voiceguard.config import AuditConfig
from voiceguard.engine import StreamingAuditor
from voiceguard.models import CallVerdict, Severity, Violation
from voiceguard.scoring import finalize


def _client(model):
    return TestClient(create_app(auditor=StreamingAuditor(model, AuditConfig())))


def test_health(model):
    assert _client(model).get("/health").json() == {"status": "ok"}


def test_audit_endpoint_and_replay(model):
    c = _client(model)
    bad = make_call(started_at="2026-12-01T22:00:00+05:30")
    r1 = c.post("/audit", json=bad).json()
    assert r1["action"] == "human_review"
    assert [v["policy"] for v in r1["violations"]] == ["calling_hours"]
    # same payload again: same answer, contact counter not bumped twice
    assert c.post("/audit", json=bad).json() == r1


def test_api_rejects_malformed_payload(model):
    r = _client(model).post("/audit", json={"call_id": "x"})
    assert r.status_code == 422


def test_batch_endpoint_orders_by_time(model):
    c = _client(model)
    calls = [make_call(call_id=f"C{i}", started_at=f"2026-12-01T1{i}:00:00+05:30")
             for i in range(5)]
    out = c.post("/audit/batch", json=list(reversed(calls))).json()
    flagged = [v["call_id"] for v in out
               if any(x["policy"] == "contact_frequency" for x in v["violations"])]
    assert flagged == ["C3", "C4"]


def _v(policy, sev):
    return Violation(policy=policy, severity=sev, turn_idx=1, evidence="e")


def test_scoring_actions_and_bounds():
    base = CallVerdict(call_id="c", agent_id="a", borrower_id="b")
    assert finalize(base).action == "pass"
    low = finalize(base.model_copy(update={"violations": [_v("x", Severity.LOW)]}))
    assert low.action == "log"
    crit = finalize(base.model_copy(update={
        "violations": [_v("a", Severity.CRITICAL), _v("b", Severity.HIGH)] * 3}))
    assert crit.action == "block_and_page"
    assert len(crit.violations) == 2  # duplicates collapsed
    assert 0.9 < crit.risk_score < 1.0


def test_config_file_rejects_unknown_keys(tmp_path):
    import json

    import pytest
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"max_contacts_per_day": 2}))
    assert AuditConfig.from_file(p).max_contacts_per_day == 2
    p.write_text(json.dumps({"max_contact_per_day": 2}))
    with pytest.raises(ValueError):
        AuditConfig.from_file(p)
