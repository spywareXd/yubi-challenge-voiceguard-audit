"""Metrics and reporting: per-policy precision/recall with bootstrap CIs, latency, throughput."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import numpy as np

from voiceguard.config import POLICIES
from voiceguard.models import CallVerdict


def _prf(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> tuple:
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 1.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f


def evaluate(verdicts: list[CallVerdict], labels: dict[str, list[str]],
             n_boot: int = 200, seed: int = 0) -> dict:
    """Call-level detection metrics per policy, with a 95% bootstrap interval over calls."""
    policies = list(POLICIES)
    ids = [v.call_id for v in verdicts if v.call_id in labels]
    vmap = {v.call_id: v.policies for v in verdicts}
    pred = np.array([[p in vmap[c] for c in ids] for p in policies], dtype=bool)
    true = np.array([[p in labels[c] for c in ids] for p in policies], dtype=bool)

    tp = (pred & true).sum(1)
    fp = (pred & ~true).sum(1)
    fn = (~pred & true).sum(1)
    p, r, f = _prf(tp, fp, fn)

    rng = np.random.default_rng(seed)
    n = len(ids)
    boot_p, boot_r = [], []
    for _ in range(n_boot if n else 0):
        idx = rng.integers(0, n, n)
        bp, bt = pred[:, idx], true[:, idx]
        pp, rr, _ = _prf((bp & bt).sum(1), (bp & ~bt).sum(1), (~bp & bt).sum(1))
        boot_p.append(pp)
        boot_r.append(rr)
    lo_p = hi_p = lo_r = hi_r = None
    if boot_p:
        lo_p, hi_p = np.percentile(np.array(boot_p), [2.5, 97.5], axis=0)
        lo_r, hi_r = np.percentile(np.array(boot_r), [2.5, 97.5], axis=0)

    per_policy = {}
    for i, pol in enumerate(policies):
        if tp[i] + fp[i] + fn[i] == 0:
            continue
        per_policy[pol] = {
            "support": int(tp[i] + fn[i]), "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]),
            "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
            "f1": round(float(f[i]), 4),
            "precision_ci95": [round(float(lo_p[i]), 4), round(float(hi_p[i]), 4)]
            if lo_p is not None else None,
            "recall_ci95": [round(float(lo_r[i]), 4), round(float(hi_r[i]), 4)]
            if lo_r is not None else None,
        }
    mp, mr, mf = _prf(tp.sum(), fp.sum(), fn.sum())
    any_pred, any_true = pred.any(0), true.any(0)
    ap, ar, af = _prf((any_pred & any_true).sum(), (any_pred & ~any_true).sum(),
                      (~any_pred & any_true).sum())
    return {
        "calls_evaluated": n,
        "micro": {"precision": round(float(mp), 4), "recall": round(float(mr), 4),
                  "f1": round(float(mf), 4)},
        "call_flagged": {"precision": round(float(ap), 4), "recall": round(float(ar), 4),
                         "f1": round(float(af), 4)},
        "per_policy": per_policy,
    }


def summarize(verdicts: list[CallVerdict], latencies_ms: list[float], stats: dict,
              metrics: dict | None, ood: dict | None = None) -> dict:
    lat = np.array(latencies_ms) if latencies_ms else np.zeros(1)
    by_agent = Counter()
    gated = Counter()
    for v in verdicts:
        if v.max_severity >= 3:
            by_agent[v.agent_id] += 1
        for x in v.violations:
            if x.asr_gated:
                gated[x.policy] += 1
    return {
        "stats": stats,
        "latency_ms": {k: round(float(np.percentile(lat, q)), 3)
                       for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))},
        "actions": dict(Counter(v.action for v in verdicts).most_common()),
        "violations_by_policy": dict(Counter(
            p for v in verdicts for p in v.policies).most_common()),
        "top_agents_high_or_critical": by_agent.most_common(5),
        "daily_volume_projection": {
            "calls_per_day_capacity": int(stats.get("throughput_calls_per_s", 0) * 86400),
            "target_calls_per_day": 100_000,
        },
        "asr_gating": {
            "gated_violations": sum(gated.values()),
            "calls_routed_to_review": sum(
                1 for v in verdicts if v.violations and not v.auto_actionable),
            "calls_auto_actioned": sum(
                1 for v in verdicts if v.violations and v.auto_actionable),
            "gated_by_policy": dict(gated.most_common()),
        },
        "metrics": metrics,
        "ood_probes": ood,
    }


def print_summary(report: dict) -> None:
    s, lat = report["stats"], report["latency_ms"]
    print("\n=== VoiceGuard audit ===")
    print(f"calls audited      {s['calls_audited']:>10,}   (input lines {s['input_lines']:,}, "
          f"duplicates dropped {s['exact_duplicates_dropped']:,}, "
          f"replays merged {s['replayed_call_ids_merged']:,}, rejected {s['rejected_lines']:,})")
    print(f"wall time          {s['wall_seconds']:>10.2f} s   with {s['workers']} workers")
    print(f"throughput         {s['throughput_calls_per_s']:>10,.0f} calls/s  -> "
          f"{report['daily_volume_projection']['calls_per_day_capacity']:,} calls/day capacity")
    print(f"per-call latency   p50 {lat['p50']:.2f} ms  p95 {lat['p95']:.2f} ms  "
          f"p99 {lat['p99']:.2f} ms")
    print(f"actions            {report['actions']}")
    m = report.get("metrics")
    if m:
        print(f"\nmicro P/R/F1       {m['micro']['precision']:.3f} / {m['micro']['recall']:.3f}"
              f" / {m['micro']['f1']:.3f}   over {m['calls_evaluated']:,} labelled calls")
        print(f"{'policy':<24}{'support':>8}{'prec':>8}{'recall':>8}{'f1':>8}   recall 95% CI")
        for pol, r in sorted(m["per_policy"].items(), key=lambda kv: -kv[1]["support"]):
            ci = r["recall_ci95"] or ["-", "-"]
            print(f"{pol:<24}{r['support']:>8}{r['precision']:>8.3f}{r['recall']:>8.3f}"
                  f"{r['f1']:>8.3f}   [{ci[0]}, {ci[1]}]")
    g = report.get("asr_gating")
    if g:
        print(f"\nasr gating         {g['gated_violations']:,} low-confidence violations, "
              f"{g['calls_routed_to_review']:,} calls sent to review instead of auto action "
              f"({g['calls_auto_actioned']:,} auto-actioned)")
    o = report.get("ood_probes")
    if o:
        print(f"ood probes         {o['passed']}/{o['cases']} exact, positives caught "
              f"{o['positives_caught']}/{o['positives']}, clean false alarms "
              f"{o['clean_false_alarms']}/{o['clean']}")
        for f in o["failures"]:
            print(f"   miss {f['name']}: expected {f['expected']} got {f['got']}")
    print()


def write_reports(report: dict, verdicts: list[CallVerdict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str),
                                         encoding="utf-8")
    with open(out_dir / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for v in verdicts:
            if v.violations:
                f.write(v.model_dump_json() + "\n")
    (out_dir / "report.html").write_text(_html(report, verdicts), encoding="utf-8")


def _html(report: dict, verdicts: list[CallVerdict]) -> str:
    e = html.escape
    s, lat = report["stats"], report["latency_ms"]
    rows = ""
    m = report.get("metrics")
    if m:
        for pol, r in sorted(m["per_policy"].items(), key=lambda kv: -kv[1]["support"]):
            sev = POLICIES[pol][0].name
            rows += (f"<tr><td>{e(pol)}</td><td class=s{sev}>{sev}</td><td>{r['support']}</td>"
                     f"<td>{r['precision']:.3f}</td><td>{r['recall']:.3f}</td>"
                     f"<td>{r['f1']:.3f}</td><td>{r['recall_ci95']}</td></tr>")
    worst = sorted((v for v in verdicts if v.violations), key=lambda v: -v.risk_score)[:25]
    cases = "".join(
        f"<tr><td>{e(v.call_id)}</td><td>{e(v.agent_id)}</td><td>{v.risk_score:.2f}</td>"
        f"<td>{e(v.action)}</td><td>{e(', '.join(sorted(v.policies)))}</td>"
        f"<td>{e(v.violations[0].evidence)}</td></tr>" for v in worst)
    cards = [
        ("calls audited", f"{s['calls_audited']:,}"),
        ("throughput", f"{s['throughput_calls_per_s']:,.0f}/s"),
        ("p99 latency", f"{lat['p99']:.2f} ms"),
        ("blocked + paged", f"{report['actions'].get('block_and_page', 0):,}"),
        ("micro F1", f"{m['micro']['f1']:.3f}" if m else "n/a"),
    ]
    g, o = report.get("asr_gating"), report.get("ood_probes")
    if g:
        cards.append(("sent to review (low asr)", f"{g['calls_routed_to_review']:,}"))
    if o:
        cards.append(("ood probes passed", f"{o['passed']}/{o['cases']}"))
    ood_rows = "".join(
        f"<tr><td>{e(f['name'])}</td><td>{e(', '.join(f['expected']) or 'clean')}</td>"
        f"<td>{e(', '.join(f['got']) or 'clean')}</td></tr>"
        for f in (o["failures"] if o else []))
    gated_rows = "".join(f"<tr><td>{e(p)}</td><td>{n}</td></tr>"
                         for p, n in (g["gated_by_policy"].items() if g else []))
    card_html = "".join(f"<div class=card><b>{v}</b><span>{k}</span></div>" for k, v in cards)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>VoiceGuard report</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#1d2433;background:#f7f8fa}}
h1{{margin:0 0 1rem}} h2{{margin-top:2rem}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap}}
.card{{background:#fff;border:1px solid #e2e5ea;border-radius:8px;padding:1rem 1.4rem}}
.card b{{display:block;font-size:1.5rem}} .card span{{color:#667}}
table{{border-collapse:collapse;background:#fff;width:100%;font-size:.9rem}}
td,th{{border-bottom:1px solid #e2e5ea;padding:.45rem .6rem;text-align:left}}
.sCRITICAL{{color:#b42318;font-weight:600}} .sHIGH{{color:#b54708}}
.sMEDIUM{{color:#175cd3}} .sLOW{{color:#667}}
</style></head><body>
<h1>VoiceGuard audit report</h1>
<div class=cards>{card_html}</div>
<h2>Detection quality (held-out phrasing)</h2>
<table><tr><th>policy</th><th>severity</th><th>support</th><th>precision</th><th>recall</th>
<th>F1</th><th>recall 95% CI</th></tr>{rows}</table>
<h2>Hand-written out-of-distribution probes: misses</h2>
<table><tr><th>probe</th><th>expected</th><th>got</th></tr>{ood_rows}</table>
<h2>Violations held for review because of low ASR confidence</h2>
<table><tr><th>policy</th><th>gated</th></tr>{gated_rows}</table>
<h2>Highest-risk calls</h2>
<table><tr><th>call</th><th>agent</th><th>risk</th><th>action</th><th>policies</th>
<th>first evidence</th></tr>{cases}</table>
<h2>Run stats</h2><pre>{e(json.dumps(s, indent=2, default=str))}</pre>
</body></html>"""
