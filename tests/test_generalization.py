"""Out-of-sample checks: the classifier never saw HELDOUT phrasings."""

import numpy as np

from voiceguard.config import AuditConfig
from voiceguard.normalize import normalize
from voiceguard.synth import phrases as P
from voiceguard.synth.generator import GenConfig, generate


def test_train_and_heldout_pools_do_not_overlap():
    for pool in (P.ABUSIVE, P.BENIGN_AGENT, P.OPT_OUT, P.HUMAN_REQUEST, P.BORROWER_SMALLTALK):
        assert not set(pool["train"]) & set(pool["heldout"])


def test_abuse_classifier_generalises_to_unseen_phrasing(model):
    cfg = AuditConfig()
    abusive = [normalize(t) for t in P.render_all(P.ABUSIVE["heldout"])]
    benign = [normalize(t) for t in P.BENIGN_AGENT["heldout"] + P.CLOSING]
    pos = model.score(abusive)
    neg = model.score(benign)
    assert (pos >= cfg.abuse_flag_threshold).mean() >= 0.85
    assert (neg >= cfg.abuse_flag_threshold).sum() == 0


def test_heldout_evaluation_quality(model, config):
    from voiceguard.engine import audit_calls, reduce_results
    from voiceguard.models import CallRecord
    from voiceguard.report import evaluate

    records, labels = generate(GenConfig(n_calls=3000, seed=99))
    recs = [CallRecord.model_validate(r) for r in records]
    verdicts, _ = reduce_results(audit_calls(recs, model, config), config)
    m = evaluate(verdicts, labels, n_boot=20)
    assert m["micro"]["precision"] >= 0.97
    assert m["micro"]["recall"] >= 0.95
    for pol, r in m["per_policy"].items():
        assert r["precision"] >= 0.9, pol
        assert r["recall"] >= 0.85, pol
    assert np.isfinite(m["micro"]["f1"])
