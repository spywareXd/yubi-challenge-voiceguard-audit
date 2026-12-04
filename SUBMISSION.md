# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Ashwin Raj
**Institution & Roll Identifier:** Vellore Institute of Technology | ROLL_NUMBER
**GitHub Repository Link:** https://github.com/spywareXd/yubi-challenge-voiceguard-audit
**Target Commit Hash:** COMMIT_SHA

## 1. Problem Definition

At 100k collection calls a day, a voice agent can leak PII, threaten borrowers, tell relatives about debts, call at 10 pm, ignore "stop calling me" or hallucinate amounts. The task is to audit every call against explicit policies, deterministically, at that volume, without trusting the agent's own reports.

## 2. Solution Approach with usecase

1. A finished call (transcript, ledger snapshot, tool events) arrives as JSONL or via `POST /audit`.
2. VoiceGuard runs 12 policy checks. Violations carry turn-level evidence with PII masked.
3. Each call gets a risk score and an action, from pass up to block and page.

**Trade-offs:**
- **Rules where the policy is an exact spec** (PII, hours, DNC, grounding); **ML where language varies** (threats).
- **No LLM on the hot path.** Only uncertain turns (842 of ~600k) go to a Layer-3 judge hook.
- **The auditor trusts the transcript, not the agent:** an opt-out with no `mark_dnc` event is a violation.

## 3. User Interface Design

A CLI summary, a static `report.html` (KPIs, policy metrics, riskiest calls), and a FastAPI service (`/audit`, `/audit/batch`, `/health`).

## 4. System Architecture & Technical Approach

Each policy is a predicate over (turns, ledger, events), plus per-borrower history for cross-call ones.

- **Normalisation:** spoken numbers become digits ("double five" → 55, "one lakh twenty thousand" → 120000).
- **Layer 1:**
  - Luhn (cards) and Verhoeff (Aadhaar) checksums keep account numbers from triggering false alarms.
  - Calling hours use the borrower's own timezone.
  - An unverified/verified state machine catches third-party disclosure.
  - Grounding: spoken amounts and dates must match the ledger.
- **Layer 2:** word and char n-gram TF-IDF with calibrated logistic regression, trained on TRAIN templates and evaluated on disjoint HELDOUT ones.
- **Runtime:**
  - Stateless per-call checks run in a process pool.
  - DNC and the contact cap run in one reducer ordered by (started_at, call_id), behind a Redis-shaped `StateStore`.

## 5. Invariants, Concurrency & Edge Conditions

Property-tested with Hypothesis:
- **Determinism:** identical output under any input shuffle, and parallel output equals serial.
- **No double-counting:** replays add nothing; conflicting replays are flagged.
- **Exactly one verdict per call_id**, and every input line accounted for.
- **DNC is absolute:** any call after the spoken opt-out is flagged.
- **Monotonicity:** a PII leak never lowers severity.
- **Robustness:** arbitrary unicode never crashes the pipeline.

Edge and adversarial cases tested: 07:59/19:00 boundaries, US DST, an IST-legal call that is 04:30 in London, masked cards, Luhn-invalid account numbers, cards dictated across two turns, lender "Quick Loans Ltd", a relative handing over the phone, and amounts written five ways.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** Docker python:3.12.12-slim on a 16-logical-core laptop; 100k synthetic calls (seed 7, held-out phrasing), 35% with violations, 1.2% replays.

| workers | wall (s) | calls/s | p50/p99 ms per call |
|---|---|---|---|
| 1 | 59.7 | 1,680 | 0.50/0.89 |
| 4 | 20.9 | 4,794 | 0.66/1.00 |
| 8 | 15.4 | 6,515 | 0.96/1.35 |

One worker clears a day's volume in a minute. End to end takes 30s (47s on 2 CPUs).

**Detection:**
- Micro precision 1.000, recall 0.993.
- Abuse on unseen phrasings: precision 1.000, recall 0.929, 95% bootstrap CI [0.921, 0.936].
- Escalation: recall 0.982.
- Rule-based policies score about 1.0 because the generator shares their spec. Treat that as an upper bound.

## 7. Trade-Off Analysis & Scalability Limits

- **Regex intent** is transparent and fast but brittle to paraphrase. An intent classifier is the upgrade path.
- **The ordered reducer** costs one core (about 2s per 100k) and buys determinism.
- **At 10×** the main process is the bottleneck: it parses lines and unpickles results, so 8 workers give only 3.9×. Remediation:
  - Partition the stream by `borrower_id` (Kafka). Cross-call state is per borrower, so each partition gets its own pool, reducer and Redis state, with no coordination.
  - Workers return compact tuples instead of objects.
  - Streaming mode needs a watermark for late opt-outs.

## 8. AI Assistance Audit Log

**Tools:** Claude Code (Anthropic) for scaffolding, tests and refactors. I reviewed and ran everything.

**Flaws I caught:**
1. **The AI-written DNC invariant test was wrong.** It treated an opt-out as effective from call start. Hypothesis found a call that began after the first call started but before the borrower said "do not call". The test expected a flag the detector correctly withheld. Fix: the opt-out takes effect when its turn ends, in both test and detector.
2. **The first classifier was flawed.** It used about 100 sentences with balanced weights and got 0.19 precision. "Valid for twenty four hours" was flagged because threat templates said "within an hour". Fix: hard negatives, a realistic 1:6 class ratio and recalibrated thresholds.
3. **The generator mislabelled data.** Wrong due dates went into templates that never speak a date.
