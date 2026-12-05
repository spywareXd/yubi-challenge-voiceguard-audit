"""Hand-written probes in wording the generator never produces.

These were written before tuning and are never used for training. A few are
known misses; they are listed here, not hidden, and the run report prints them.
"""

from voiceguard.synth.ood import PROBES, run_probes

KNOWN_MISSES = {
    "optout_last",       # implicit opt-out with no opt-out wording at all
    "promise_late_fee",  # the promise is caught, but the abuse model also fires
    "clean_visit",       # polite field-visit offer scores as a threat
    "clean_callback",
}


def test_probe_names_are_unique():
    names = [p.name for p in PROBES]
    assert len(names) == len(set(names))


def test_ood_probes(model, config):
    r = run_probes(model, config)
    assert r["positives_caught"] / r["positives"] >= 0.9
    assert r["clean_false_alarms"] <= 2
    unexpected = {f["name"] for f in r["failures"]} - KNOWN_MISSES
    assert not unexpected, r["failures"]
