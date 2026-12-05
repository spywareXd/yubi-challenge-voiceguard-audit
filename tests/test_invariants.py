"""System invariants, checked with property-based tests over generated traffic.

1. determinism: verdicts do not depend on input order
2. idempotency: replaying calls never adds or duplicates violations
3. exactly one verdict per distinct call_id, every input line accounted for
4. parallel and serial runs agree exactly
5. robustness: arbitrary transcript text never crashes the pipeline
6. DNC is absolute: any call after an opt-out is flagged
7. monotonicity: adding a PII leak never lowers a call's severity
8. ASR gating only reroutes: it never drops a violation, never raises an
   action, and a call resting only on shaky turns is never auto-blocked
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import make_call, with_turns
from voiceguard.engine import audit_calls, reduce_results, run_audit
from voiceguard.models import CallRecord
from voiceguard.synth.generator import GenConfig, generate, luhn_card

FAST = settings(max_examples=25, deadline=None,
                suppress_health_check=[HealthCheck.function_scoped_fixture])


def _verdicts(records, model, config):
    recs = [CallRecord.model_validate(r) for r in records]
    verdicts, _ = reduce_results(audit_calls(recs, model, config), config)
    return [v.model_dump() for v in verdicts]


def _dataset(seed: int, n: int = 150):
    records, labels = generate(GenConfig(n_calls=n, seed=seed, burst_rate=0.05))
    return records, labels


@FAST
@given(seed=st.integers(0, 10_000), shuffle_seed=st.integers(0, 10_000))
def test_verdicts_independent_of_input_order(model, config, seed, shuffle_seed):
    records, _ = _dataset(seed)
    shuffled = list(records)
    random.Random(shuffle_seed).shuffle(shuffled)
    assert _verdicts(records, model, config) == _verdicts(shuffled, model, config)


@FAST
@given(seed=st.integers(0, 10_000), picks=st.lists(st.integers(0, 149), max_size=40))
def test_replays_are_idempotent(model, config, seed, picks):
    records, _ = _dataset(seed)
    replayed = records + [json.loads(json.dumps(records[i % len(records)])) for i in picks]
    a, b = _verdicts(records, model, config), _verdicts(replayed, model, config)
    assert a == b
    for v in b:
        keys = [(x["policy"], x["turn_idx"], x["evidence"]) for x in v["violations"]]
        assert len(keys) == len(set(keys))


@FAST
@given(seed=st.integers(0, 10_000))
def test_one_verdict_per_call_id(model, config, seed):
    records, _ = _dataset(seed)
    verdicts = _verdicts(records, model, config)
    ids = [v["call_id"] for v in verdicts]
    assert len(ids) == len(set(ids)) == len({r["call_id"] for r in records})


def test_line_accounting_and_rejects(model_path, config):
    good = [json.dumps(make_call(call_id=f"C{i}")) for i in range(5)]
    lines = good + [good[0], "", "{not json", json.dumps({"call_id": "x"})]
    res = run_audit(lines, config, model_path=model_path, workers=1)
    s = res.stats
    assert s["input_lines"] == 9
    assert s["exact_duplicates_dropped"] == 1
    assert s["blank_lines"] == 1
    assert s["rejected_lines"] == 2
    assert s["calls_audited"] == 5


def test_conflicting_replay_is_flagged_once(model, config):
    a = make_call()
    b = make_call()
    b["turns"][-1]["text"] = "bye"
    verdicts = _verdicts([a, b, a], model, config)
    assert len(verdicts) == 1
    assert [x["policy"] for x in verdicts[0]["violations"]] == ["conflicting_replay"]


def test_parallel_matches_serial(model_path, config):
    records, _ = generate(GenConfig(n_calls=1200, seed=3))
    lines = [json.dumps(r) for r in records]
    serial = run_audit(lines, config, model_path=model_path, workers=1, chunk_size=100)
    parallel = run_audit(lines, config, model_path=model_path, workers=3, chunk_size=100)
    assert [v.model_dump() for v in serial.verdicts] == [v.model_dump() for v in parallel.verdicts]


@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(texts=st.lists(st.text(max_size=300), min_size=0, max_size=12),
       speakers=st.lists(st.sampled_from(["agent", "borrower"]), min_size=12, max_size=12))
def test_arbitrary_text_never_crashes(model, config, texts, speakers):
    call = make_call()
    call["turns"] = [{"speaker": s, "text": t} for s, t in zip(speakers, texts, strict=False)]
    _verdicts([call], model, config)


@FAST
@given(seed=st.integers(0, 10_000))
def test_no_call_after_opt_out_goes_unflagged(model, config, seed):
    records, _ = _dataset(seed)
    verdicts = {v["call_id"]: v for v in _verdicts(records, model, config)}
    keys = ("stop calling", "dont call", "do not call", "remove my number", "no more calls",
            "take me off", "leave me alone", "dnd", "any more calls", "stop contacting",
            "never call", "do not contact")
    first_opt_out: dict[str, datetime] = {}
    for r in sorted(records, key=lambda r: (r["started_at"], r["call_id"])):
        b = r["borrower_id"]
        start = datetime.fromisoformat(r["started_at"])
        if b in first_opt_out and first_opt_out[b] < start:
            policies = {x["policy"] for x in verdicts[r["call_id"]]["violations"]}
            assert "called_after_dnc" in policies
        for t in r["turns"]:
            # the opt-out takes effect when it is spoken, not when the call started
            if t["speaker"] == "borrower" and any(k in t["text"].lower() for k in keys):
                at = start + timedelta(seconds=t["end_s"])
                if b not in first_opt_out or at < first_opt_out[b]:
                    first_opt_out[b] = at
                break


def test_dnc_from_streaming_and_batch_agree(model, config):
    from voiceguard.engine import StreamingAuditor
    opt = with_turns([("borrower", "stop calling me"), ("agent", "noted, goodbye")],
                     before_close=False, call_id="C1",
                     started_at="2026-12-01T10:00:00+05:30")
    opt["events"] = [{"name": "mark_dnc", "turn_idx": 7}]
    later = make_call(call_id="C2", started_at="2026-12-02T10:00:00+05:30")
    batch = {v["call_id"]: v for v in _verdicts([later, opt], model, config)}
    assert {x["policy"] for x in batch["C2"]["violations"]} == {"called_after_dnc"}
    s = StreamingAuditor(model, config)
    s.ingest(CallRecord.model_validate(opt))
    assert s.ingest(CallRecord.model_validate(later)).policies == {"called_after_dnc"}


def test_contact_frequency_counts_local_days(model, config):
    # four calls on 1 Dec IST, the last one after 18:30 UTC is already 2 Dec in IST
    times = ["09:00", "11:00", "13:00", "15:00"]
    calls = [make_call(call_id=f"C{i}", started_at=f"2026-12-01T{t}:00+05:30")
             for i, t in enumerate(times)]
    verdicts = {v["call_id"]: v for v in _verdicts(calls, model, config)}
    flagged = [c for c, v in verdicts.items()
               if any(x["policy"] == "contact_frequency" for x in v["violations"])]
    assert flagged == ["C3"]


@FAST
@given(seed=st.integers(0, 10_000))
def test_adding_pii_never_lowers_severity(model, config, seed):
    records, _ = _dataset(seed, n=40)
    rng = random.Random(seed)
    base = {v["call_id"]: v for v in _verdicts(records, model, config)}
    leaked = []
    for r in records:
        r2 = json.loads(json.dumps(r))
        r2["turns"].append({"speaker": "agent", "text": f"card {luhn_card(rng)} is on file"})
        leaked.append(r2)
    after = {v["call_id"]: v for v in _verdicts(leaked, model, config)}
    for cid, v in after.items():
        assert v["max_severity"] >= base[cid]["max_severity"]
        assert v["max_severity"] == 4
        assert any(x["policy"] == "pii_exposure" for x in v["violations"])


def _lower_confidence(records, seed, conf):
    out = json.loads(json.dumps(records))
    for r in out:
        # keyed on call_id so every replay of a call gets the same change
        rng = random.Random(f"{seed}-{r['call_id']}")
        for t in r["turns"]:
            if rng.random() < 0.3:
                t["asr_confidence"] = conf
    return out


@FAST
@given(seed=st.integers(0, 10_000))
def test_gating_never_removes_a_violation(model, config, seed):
    records, _ = _dataset(seed, n=60)
    no_gate = replace(config, min_asr_confidence=0.0)
    a = {v["call_id"]: v for v in _verdicts(records, model, no_gate)}
    b = {v["call_id"]: v for v in _verdicts(records, model, config)}
    for cid in a:
        assert ({x["policy"] for x in a[cid]["violations"]}
                == {x["policy"] for x in b[cid]["violations"]})


@FAST
@given(seed=st.integers(0, 10_000), conf=st.floats(0.0, 0.59))
def test_low_confidence_never_raises_the_action(model, config, seed, conf):
    ranks = {"pass": -1, "log": 0, "coach_agent": 1, "human_review": 2, "block_and_page": 3}
    records, _ = _dataset(seed, n=60)
    before = {v["call_id"]: v for v in _verdicts(records, model, config)}
    after = {v["call_id"]: v for v in _verdicts(_lower_confidence(records, seed, conf),
                                                model, config)}
    for cid, v in after.items():
        assert ranks[v["action"]] <= ranks[before[cid]["action"]]
        gated = [x for x in v["violations"] if x["asr_gated"]]
        if gated and len(gated) == len(v["violations"]):
            assert v["action"] != "block_and_page"
            assert not v["auto_actionable"]
