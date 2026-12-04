"""HTTP front end for online (per call) auditing."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from voiceguard.classifier import load_or_train
from voiceguard.config import AuditConfig
from voiceguard.engine import StreamingAuditor
from voiceguard.models import CallRecord, CallVerdict


def create_app(model_path: Path | None = None, config_path: str | None = None,
               auditor: StreamingAuditor | None = None) -> FastAPI:
    if auditor is None:
        auditor = StreamingAuditor(load_or_train(model_path), AuditConfig.from_file(config_path))
    app = FastAPI(title="VoiceGuard", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/audit", response_model=CallVerdict)
    def audit(call: CallRecord) -> CallVerdict:
        return auditor.ingest(call)

    @app.post("/audit/batch", response_model=list[CallVerdict])
    def audit_batch(calls: list[CallRecord]) -> list[CallVerdict]:
        ordered = sorted(calls, key=lambda c: (c.started_at, c.call_id))
        return [auditor.ingest(c) for c in ordered]

    return app
