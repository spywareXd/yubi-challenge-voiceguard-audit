"""Audit pipeline.

    raw JSONL lines
      -> exact-duplicate filter (hash of the raw line)
      -> worker pool: parse + validate, normalise, batch classifier, detectors
      -> pick one canonical record per call_id (replays never double count)
      -> single-writer reducer in (started_at, call_id) order: cross-call checks
      -> scoring -> one verdict per call_id

Per-call work is stateless, so it scales across processes. Cross-call work is
ordered and single threaded, which is what makes the result deterministic no
matter how the input is shuffled or how many workers run.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from pydantic import ValidationError

from voiceguard.classifier import DEFAULT_MODEL_PATH, INTENTS, Models, load_or_train
from voiceguard.config import METADATA_POLICIES, AuditConfig
from voiceguard.detectors import DEFAULT_DETECTORS, CallContext
from voiceguard.detectors.calling_hours import zone
from voiceguard.detectors.opt_out import opt_out_turn
from voiceguard.models import CallRecord, CallVerdict, Speaker, Violation
from voiceguard.normalize import normalize
from voiceguard.scoring import finalize
from voiceguard.state import CallMeta, CrossCallChecker, InMemoryStore, StateStore

# ---------------------------------------------------------------- per call


@dataclass
class PerCallResult:
    verdict: CallVerdict
    meta: CallMeta
    latency_ms: float


def content_hash(call: CallRecord) -> str:
    blob = json.dumps(call.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(blob.encode(), digest_size=12).hexdigest()


def build_meta(call: CallRecord, ctx: CallContext) -> CallMeta:
    tz = zone(call.borrower_tz)
    local = call.started_at.astimezone(tz) if tz else call.started_at
    o = opt_out_turn(ctx)
    opt_out_at = None
    if o is not None:
        opt_out_at = call.started_at + timedelta(seconds=call.turns[o].end_s)
    return CallMeta(
        call_id=call.call_id,
        borrower_id=call.borrower_id,
        started_at=call.started_at,
        local_day=local.date(),
        opt_out_at=opt_out_at,
        content_hash=content_hash(call),
    )


def _batch_scores(calls: list[CallRecord], norms: list[list[str]], models: Models):
    """Score agent turns for abuse and borrower turns for intent, one batch each."""
    agent_texts, agent_owners, b_texts, b_owners = [], [], [], []
    for ci, c in enumerate(calls):
        for ti, t in enumerate(c.turns):
            if not norms[ci][ti]:
                continue
            if t.speaker == Speaker.AGENT:
                agent_texts.append(norms[ci][ti])
                agent_owners.append((ci, ti))
            else:
                b_texts.append(norms[ci][ti])
                b_owners.append((ci, ti))
    # Agents reuse scripted lines (openings, disclosures, closings), so many turns
    # are identical. Vectorising is the expensive part; do each distinct text once.
    agent_uniq = list(dict.fromkeys(agent_texts))
    abuse_by_text = dict(zip(agent_uniq, models.score(agent_uniq).tolist(), strict=True))
    b_uniq = list(dict.fromkeys(b_texts))
    intent_by_text = {
        text: {name: float(p) for name, p in zip(INTENTS, row, strict=True) if name != "none"}
        for text, row in zip(b_uniq, models.score_intents(b_uniq), strict=True)
    }
    abuse: list[dict[int, float]] = [{} for _ in calls]
    for (ci, ti), text in zip(agent_owners, agent_texts, strict=True):
        abuse[ci][ti] = abuse_by_text[text]
    intents: list[dict[int, dict[str, float]]] = [{} for _ in calls]
    for (ci, ti), text in zip(b_owners, b_texts, strict=True):
        intents[ci][ti] = intent_by_text[text]
    return abuse, intents


def gate_low_confidence(call: CallRecord, violations: list[Violation],
                        config: AuditConfig) -> list[Violation]:
    """Mark transcript violations that rest on a turn the ASR was unsure about.

    Nothing is dropped: the violation is still reported, it just cannot trigger
    an automatic block on its own (see scoring.finalize).
    """
    out = []
    for v in violations:
        turns = [t for t in (v.turn_idx, v.trigger_turn) if t is not None]
        if v.policy in METADATA_POLICIES or not turns:
            out.append(v)
            continue
        conf = min(call.turns[t].asr_confidence for t in turns)
        out.append(v.model_copy(update={
            "confidence": conf, "asr_gated": conf < config.min_asr_confidence}))
    return out


def audit_calls(calls: list[CallRecord], model: Models, config: AuditConfig,
                detectors=DEFAULT_DETECTORS) -> list[PerCallResult]:
    """Run every per-call detector. Model scoring is batched across the list."""
    t0 = time.perf_counter()
    norms = [[normalize(t.text) for t in c.turns] for c in calls]
    abuse, intents = _batch_scores(calls, norms, model)
    shared_ms = (time.perf_counter() - t0) * 1000 / max(1, len(calls))

    results = []
    for ci, call in enumerate(calls):
        t1 = time.perf_counter()
        ctx = CallContext(call=call, norm=norms[ci], config=config,
                          abuse_scores=abuse[ci], intent_scores=intents[ci])
        for det in detectors:
            ctx.found.extend(det.check(ctx))
        violations = gate_low_confidence(call, ctx.found, config)
        review = ctx.review_turns + [v.turn_idx for v in violations
                                     if v.asr_gated and v.turn_idx is not None]
        verdict = CallVerdict(call_id=call.call_id, agent_id=call.agent_id,
                              borrower_id=call.borrower_id, violations=violations,
                              review_turns=review)
        meta = build_meta(call, ctx)
        latency = shared_ms + (time.perf_counter() - t1) * 1000
        results.append(PerCallResult(verdict, meta, latency))
    return results


# ---------------------------------------------------------------- workers

_W_MODEL: Models | None = None
_W_CONFIG: AuditConfig | None = None


def _init_worker(model_path: str, config: dict) -> None:
    global _W_MODEL, _W_CONFIG
    _W_MODEL = Models.load(Path(model_path))
    cfg = dict(config)
    cfg["disabled_policies"] = tuple(cfg.get("disabled_policies", ()))
    _W_CONFIG = AuditConfig(**cfg)


def _audit_chunk(lines: list[tuple[int, str]]) -> tuple[list[PerCallResult], list[dict]]:
    assert _W_MODEL is not None and _W_CONFIG is not None
    calls, rejected = [], []
    for line_no, line in lines:
        t0 = time.perf_counter()
        try:
            calls.append((CallRecord.model_validate_json(line), time.perf_counter() - t0))
        except ValidationError as e:
            rejected.append({"line": line_no, "error": e.errors()[0]["msg"]})
    results = audit_calls([c for c, _ in calls], _W_MODEL, _W_CONFIG)
    for r, (_, parse_s) in zip(results, calls, strict=True):
        r.latency_ms += parse_s * 1000
    return results, rejected


def _chunks(lines: Iterable[tuple[int, str]], size: int) -> Iterator[list[tuple[int, str]]]:
    buf = []
    for item in lines:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


# ---------------------------------------------------------------- batch run


@dataclass
class AuditResult:
    verdicts: list[CallVerdict]
    latencies_ms: list[float]
    stats: dict = field(default_factory=dict)


def _sort_key(r: PerCallResult) -> tuple:
    return (r.meta.started_at, r.meta.call_id, r.meta.content_hash)


def reduce_results(results: list[PerCallResult], config: AuditConfig,
                   store: StateStore | None = None) -> tuple[list[CallVerdict], int]:
    """Pick canonical replays, apply cross-call checks in time order, score.

    The canonical record for a call_id is the first by (started_at, hash), so
    the choice does not depend on arrival order.
    """
    store = store or InMemoryStore()
    checker = CrossCallChecker(store, config)
    by_id: dict[str, list[PerCallResult]] = {}
    for r in results:
        by_id.setdefault(r.meta.call_id, []).append(r)

    canon: list[PerCallResult] = []
    conflicts = 0
    for group in by_id.values():
        group.sort(key=_sort_key)
        first = group[0]
        hashes = {g.meta.content_hash for g in group}
        if len(hashes) > 1:
            conflicts += 1
            first.verdict.violations.append(Violation(
                policy="conflicting_replay", severity=1, turn_idx=None,
                evidence=f"{len(hashes)} versions of this call_id", detector="ingest"))
        canon.append(first)

    canon.sort(key=_sort_key)
    verdicts = []
    for r in canon:
        r.verdict.violations.extend(checker.apply(r.meta))
        verdicts.append(finalize(r.verdict, config.disabled_policies))
    verdicts.sort(key=lambda v: v.call_id)
    return verdicts, conflicts


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def run_audit(lines: Iterable[str], config: AuditConfig | None = None,
              model_path: Path | None = None, workers: int | None = None,
              chunk_size: int = 400) -> AuditResult:
    config = config or AuditConfig()
    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    load_or_train(model_path)  # make sure the artifact exists before workers load it
    workers = workers or default_workers()

    t0 = time.perf_counter()
    total = dup_lines = blank = 0
    seen_raw: set[bytes] = set()

    def unique_lines() -> Iterator[tuple[int, str]]:
        nonlocal total, dup_lines, blank
        for n, line in enumerate(lines, 1):
            total += 1
            line = line.strip()
            if not line:
                blank += 1
                continue
            h = hashlib.blake2b(line.encode(), digest_size=12).digest()
            if h in seen_raw:
                dup_lines += 1
                continue
            seen_raw.add(h)
            yield n, line

    results: list[PerCallResult] = []
    rejected: list[dict] = []
    if workers == 1:
        _init_worker(str(model_path), config.to_dict())
        for chunk in _chunks(unique_lines(), chunk_size):
            res, rej = _audit_chunk(chunk)
            results.extend(res)
            rejected.extend(rej)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(model_path), config.to_dict())) as pool:
            for res, rej in pool.map(_audit_chunk, _chunks(unique_lines(), chunk_size)):
                results.extend(res)
                rejected.extend(rej)
    t_parallel = time.perf_counter() - t0

    verdicts, conflicts = reduce_results(results, config)
    wall = time.perf_counter() - t0
    replays = len(results) - len(verdicts)
    stats = {
        "input_lines": total,
        "blank_lines": blank,
        "exact_duplicates_dropped": dup_lines,
        "rejected_lines": len(rejected),
        "rejected_samples": rejected[:5],
        "replayed_call_ids_merged": replays,
        "conflicting_replays": conflicts,
        "calls_audited": len(verdicts),
        "workers": workers,
        "wall_seconds": round(wall, 3),
        "parallel_stage_seconds": round(t_parallel, 3),
        "reduce_stage_seconds": round(wall - t_parallel, 3),
        "throughput_calls_per_s": round(len(results) / wall, 1) if wall else 0.0,
        "review_queue_turns": sum(len(v.review_turns) for v in verdicts),
    }
    # every input line is accounted for exactly once
    assert total == blank + dup_lines + len(rejected) + len(results)
    return AuditResult(verdicts, [r.latency_ms for r in results], stats)


# ---------------------------------------------------------------- streaming


class StreamingAuditor:
    """Online mode for the API: one call at a time against a shared state store.

    Same hash replayed -> the cached verdict comes back and no state changes.
    Same call_id, different content -> audited, flagged as conflicting_replay,
    but contact counters and DNC are not touched a second time.
    """

    def __init__(self, model: Models, config: AuditConfig | None = None,
                 store: StateStore | None = None, judge=None):
        self.model = model
        self.config = config or AuditConfig()
        self.store = store or InMemoryStore()
        self.checker = CrossCallChecker(self.store, self.config)
        self.judge = judge
        self._cache: dict[str, CallVerdict] = {}

    def ingest(self, call: CallRecord) -> CallVerdict:
        result = audit_calls([call], self.model, self.config)[0]
        verdict = result.verdict
        prev = self.store.seen(call.call_id)
        if prev == result.meta.content_hash and call.call_id in self._cache:
            return self._cache[call.call_id]
        if prev is not None:
            verdict.violations.append(Violation(
                policy="conflicting_replay", severity=1, evidence="content changed",
                detector="ingest"))
            return finalize(verdict, self.config.disabled_policies)
        verdict.violations.extend(self._judge(call, verdict))
        verdict.violations.extend(self.checker.apply(result.meta))
        final = finalize(verdict, self.config.disabled_policies)
        self._cache[call.call_id] = final
        return final

    def _judge(self, call: CallRecord, verdict: CallVerdict) -> list[Violation]:
        if self.judge is None:
            return []
        out = []
        for i in verdict.review_turns:
            p = self.judge.review(call.turns[i].text)
            if p is not None and p >= self.config.abuse_flag_threshold:
                out.append(Violation(policy="abusive_language", severity=4, turn_idx=i,
                                     evidence=f"judge p={p:.2f}", detector="judge"))
        return out


