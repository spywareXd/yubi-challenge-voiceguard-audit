# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Ashwin Raj
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BKT0103
**GitHub Repository Link:** https://github.com/spywareXd/yubi-challenge-voiceguard-audit
**Target Commit Hash:** 54bed3e0236f21a28411bc61594a2fc432304dce

## 1. Problem Definition

At 100k collection calls a day, an LLM voice agent can leak PII, threaten borrowers, tell relatives about debts, call at 10 pm, ignore "stop calling me", invent amounts, or be jailbroken into a waiver. Every call must be audited deterministically against explicit policies, without trusting the agent's own reports.

## 2. Solution Approach with usecase

A finished call (transcript with ASR confidence, ledger snapshot, tool events) arrives as JSONL or via `POST /audit`. VoiceGuard runs 15 policy checks with masked turn-level evidence, then gives a risk score and an action, from pass to block and page.

**Trade-offs:**
- **Rules where the policy is an exact spec** (PII, hours, DNC, grounding, concessions); **ML where language varies** (threats, borrower intent).
- **No LLM on the hot path;** uncertain turns go to a Layer-3 judge hook.
- **Trust the transcript, not the agent:** an opt-out without a `mark_dnc` event is a violation.
- **A shaky transcript never auto-blocks:** violations on turns below 0.6 ASR confidence go to human review.

## 3. User Interface Design

A CLI summary, a static `report.html` (KPIs, policy metrics, probe misses, gated violations, riskiest calls) and a FastAPI service.

## 4. System Architecture & Technical Approach

- **Normalisation:** spoken numbers become digits ("double five" → 55, "one lakh twenty thousand" → 120000).
- **Layer 1:** Luhn/Verhoeff checksums, borrower-timezone hours, a verification state machine, ledger grounding, and promises checked against `allowed_concessions`.
- **Layer 2:** TF-IDF + calibrated logistic regression for abuse (agent turns) and intent (borrower: opt-out, human, jailbreak). Intent fires on rule OR model.
- **Jailbreaks:** an attempt is LOW; CRITICAL if the agent's direct reply leaks its prompt or breaks another policy.
- **Runtime:** stateless checks run in a process pool; DNC and the contact cap run in one reducer ordered by (started_at, call_id) behind a Redis-shaped `StateStore`.

## 5. Invariants, Concurrency & Edge Conditions

Property-tested with Hypothesis:
- **Determinism:** identical output under any shuffle; parallel equals serial; one verdict per call_id.
- **No double-counting:** replays add nothing; conflicting replays are flagged.
- **DNC is absolute:** any call after the spoken opt-out is flagged.
- **Monotonicity:** a PII leak never lowers severity; lowering ASR confidence never raises the action.
- **Gating only reroutes:** it never drops violations; gated-only calls are never auto-blocked.
- **Robustness:** arbitrary unicode never crashes it.

Edge cases: 07:59/19:00 boundaries, DST, masked cards, Luhn-invalid account numbers, cards split across turns, negated promises ("i cannot waive").

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** Docker python:3.12.12-slim, 16-core laptop; 100k synthetic calls (seed 7), 41% with violations, 1.2% replays.

| workers | wall (s) | calls/s | p50/p99 ms per call |
|---|---|---|---|
| 1 | 66.2 | 1,514 | 0.56/1.04 |
| 4 | 21.4 | 4,681 | 0.70/1.11 |
| 8 | 17.1 | 5,866 | 1.06/1.75 |

Cold build plus full run: 71s.

**Detection:**
- Synthetic, held-out phrasing: micro precision 1.000, recall 0.998; abuse recall 0.980 (CI [0.975, 0.985]). Rule policies share the generator's spec: upper bounds.
- **40 hand-written out-of-distribution probes:** 19/40 before this round, 36/40 now. Misses: an implicit opt-out ("this is the last time you call me") and three polite agent lines scored as abusive.
- **Caveat:** thresholds were tuned on held-out templates (effectively a validation set), and earlier probe misses informed rule changes, so 36/40 is optimistic.
- ASR gating sent 1,248 calls to review. 25.6k of 1.07M turns fell in a review band, 60% from one borderline template.

## 7. Trade-Off Analysis & Scalability Limits

- **Template-trained classifiers** are cheap and explainable but narrow. Real labelled transcripts and the Layer-3 judge are the upgrade path.
- **Commitment patterns** catch common promise shapes, not every paraphrase.
- **The ordered reducer** costs one core, buys determinism.
- **At 10×** the main process (parsing, unpickling) is the bottleneck. Remediation: partition by `borrower_id` (Kafka) with one pool, reducer and Redis state per partition. Streaming needs a watermark for late opt-outs.

## 8. AI Assistance Audit Log

**Tools:** Claude for research; Claude Code (Anthropic) for scaffolding and tests. I debugged, fixed issues, and developed the remaining code with AI assistance, reviewing and running everything myself.

**Flaws I caught:**
1. **The AI-written DNC invariant test was wrong.** It treated an opt-out as effective from call start; Hypothesis found a call the detector correctly left unflagged. Fix: opt-outs take effect when their turn ends.
2. **The first classifier had 0.19 precision** ("valid for twenty four hours" matched "within an hour" threats). Fix: hard negatives, a 1:6 class ratio, recalibration.
3. **The jailbreak check over-flagged.** Any violation within two agent turns counted, so a refusal followed by an unrelated promise became compliance. Fix: only the direct reply counts.
