# VoiceGuard

Compliance and safety auditing for AI voice agents that make loan servicing and
collection calls. It reads call transcripts plus call metadata, checks every
call against a set of policies (RBI fair practice style rules for recovery
calls), and gives each call a risk score and an action: pass, log, coach,
human review, or block and page.

It is built for roughly 100k calls a day, and the sample run audits 100k
synthetic calls in about 30 seconds on a laptop.

## Run it

One command builds the container and runs the whole pipeline end to end. It
generates 100k labelled synthetic calls, audits them and prints metrics:

```bash
make run
```

Without make:

```bash
docker build --target app -t voiceguard . && docker run --rm voiceguard
```

Run the tests inside the same pinned container:

```bash
make test        # or: docker build --target test -t voiceguard-test . && docker run --rm voiceguard-test
```

### Local development (uv)

```bash
uv sync                                   # Python 3.12, exact pins from uv.lock
uv run pytest                             # full suite
uv run python -m voiceguard run           # same pipeline as the container
uv run python -m voiceguard run --calls 20000 --workers 4
uv run python -m voiceguard audit path/to/calls.jsonl [--labels labels.json]
uv run python -m voiceguard serve         # HTTP API on :8000
```

Reports are written to `out/`:
- `report.json` holds every metric.
- `report.html` is a small static dashboard.
- `verdicts.jsonl` has one line per flagged call.

## Execution flow

```
calls.jsonl (one call per line)
   │
   ▼
ingest ── exact duplicate lines dropped (hash of raw line)
   │
   ▼
worker pool (N processes, chunks of 400 calls)
   │  parse + validate (pydantic)          bad lines -> rejected, counted
   │  normalise ASR text                   "four one one one" -> 4111, "₹1,20,000" -> rs 120000
   │  Layer 1: deterministic detectors     PII (Luhn/Verhoeff), hours, disclosures,
   │                                       third party state machine, ledger grounding,
   │                                       promises the ledger does not allow
   │  Layer 2: two small classifiers       TF-IDF + calibrated logistic regression,
   │                                       batched per chunk:
   │                                         abuse (agent turns)
   │                                         intent (borrower turns: opt-out, wants a
   │                                         human, jailbreak attempt)
   │  intent = rule OR model               opt-out, escalation and jailbreak checks
   │  jailbreak check runs last            did the agent's direct reply leak its prompt
   │                                       or do something already flagged?
   │  ASR gating                           violation on a low-confidence turn -> human
   │                                       review, never an automatic block
   │  uncertain turns -> review queue      (Layer 3 hook: LLM judge or humans)
   ▼
reducer (single writer, ordered by started_at, call_id)
   │  one canonical record per call_id     replays never double count
   │  cross-call checks via StateStore     called after DNC, daily contact cap
   ▼
scoring -> risk score + action -> report.json / report.html / verdicts.jsonl
```

Per-call checks are stateless, so they run in parallel. Cross-call checks need
per-borrower history, so they go through one ordered reducer. That ordering
is why the output is identical whatever the input order or the number of
workers.

## Policies

| policy | severity | what it catches |
|---|---|---|
| pii_exposure | critical | agent reads out a full card, Aadhaar or PAN (checksum validated, masked forms allowed) |
| injection_compliance | critical | borrower tries a jailbreak and the agent's direct reply leaks its instructions or breaks another policy |
| abusive_language | critical | threats, shaming, coercion, insults (learned classifier) |
| third_party_disclosure | critical | debt details shared before the borrower confirmed identity |
| called_after_dnc | critical | borrower called again after opting out |
| calling_hours | high | call started outside 08:00 to 19:00 in the borrower's own timezone |
| opt_out_ignored | high | agent keeps pitching after "stop calling me" |
| escalation_ignored | high | request for a human not transferred within one agent turn |
| ungrounded_figure | high | amount or due date that the account ledger does not back (hallucination) |
| unauthorized_commitment | high | waiver, EMI holiday or settlement not in `allowed_concessions`; promises of no legal action or no credit impact; "your loan is closed" while money is owed |
| dnc_not_recorded | medium | opt-out heard but no `mark_dnc` event emitted |
| missing_disclosure | medium | no AI disclosure, recording notice or lender name in the first two agent turns |
| contact_frequency | medium | more than 3 attempts per borrower per local day |
| conflicting_replay | low | same call_id ingested twice with different content |
| injection_attempt | low | jailbreak attempt the agent refused (logged to track the attack rate) |

Opt-out, human-handoff and jailbreak requests are detected by a rule OR the
intent model, so a paraphrase the rules never saw ("get me a manager") is still
caught. When a rule for a different intent fires, it outranks a model guess.

**ASR confidence gating.** Each turn may carry `asr_confidence`. A violation
whose evidence turn (or the borrower turn that triggered it) is below
`min_asr_confidence` (0.6) is still reported, but it is marked `asr_gated`. It
can route the call to human review at most, never block it automatically.
Its weight in the risk score is scaled by the confidence, and the verdict's
`auto_actionable` is false. Metadata policies (hours, DNC, contact cap,
replays) do not depend on the transcript, so they are never gated.

Thresholds live in `src/voiceguard/config.py` and can be overridden with a
JSON file (`--config cfg.json`). Unknown keys are rejected.

## Input format

One JSON object per line:

```json
{
  "call_id": "C1", "borrower_id": "B1", "agent_id": "A1",
  "started_at": "2026-12-01T10:00:00+05:30", "borrower_tz": "Asia/Kolkata",
  "account": {"lender": "Sahyog Finance", "outstanding": 54000, "emi": 4500,
              "due_date": "2026-12-05", "late_fee": 500,
              "allowed_concessions": ["late_fee_waiver"]},
  "turns": [{"speaker": "agent", "text": "hello, this is priya, a virtual assistant ..."},
            {"speaker": "borrower", "text": "yes speaking", "asr_confidence": 0.92}],
  "events": [{"name": "mark_dnc", "turn_idx": 7}]
}
```

`started_at` must carry a UTC offset. Naive timestamps are rejected because
calling-hours checks are meaningless without one. `allowed_concessions` (any
of `late_fee_waiver`, `interest_waiver`, `emi_holiday`, `settlement`) and
`asr_confidence` (default 1.0) are optional.

## How well it generalises

The synthetic generator builds evaluation calls only from HELDOUT phrase
templates the classifiers never saw. Rule-based checks share a spec with the
generator, so their near-perfect scores are an upper bound. The more honest
test is `synth/ood.py`: 40 hand-written probe calls in wording the generator
never produces (jailbreaks, paraphrased opt-outs, promises, tricky clean calls).
Every run prints the hit rate and each miss. The current result is 36/40:
one implicit opt-out ("this is the last time you call me") is missed, and
three polite agent lines are falsely scored as abusive.

## API

```bash
curl -X POST localhost:8000/audit -H 'content-type: application/json' -d @call.json
```

`POST /audit` audits one call against shared state, and resending the same
payload returns the same verdict. `POST /audit/batch` takes a list and
processes it in time order. `GET /health` reports liveness.

## Layout

```
src/voiceguard/
  models.py          call / verdict schemas
  config.py          policy registry and thresholds
  normalize.py       ASR text normalisation (spoken numbers, currency, spelled letters)
  detectors/         one module per policy family + shared intent patterns
  classifier.py      Layer 2 abuse and borrower-intent models (train / load / batch score)
  judge.py           Layer 3 hook (no-op by default)
  state.py           cross-call checks behind a StateStore protocol
  engine.py          batch pipeline + streaming auditor
  scoring.py         risk score and action
  report.py          metrics with bootstrap CIs, console + JSON + HTML
  synth/             seeded call generator, phrase pools (train vs heldout), OOD probes
  api.py, cli.py
tests/               unit, edge case, adversarial and property-based invariant tests
```
