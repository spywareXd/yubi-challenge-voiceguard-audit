from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from voiceguard.classifier import DEFAULT_MODEL_PATH, Models, load_or_train
from voiceguard.config import AuditConfig
from voiceguard.engine import default_workers, run_audit
from voiceguard.report import evaluate, print_summary, summarize, write_reports
from voiceguard.synth.generator import GenConfig, write_dataset
from voiceguard.synth.ood import run_probes


def _audit_file(calls: Path, labels: Path | None, args) -> dict:
    config = AuditConfig.from_file(args.config)
    with open(calls, encoding="utf-8") as f:
        result = run_audit(f, config=config, model_path=args.model, workers=args.workers)
    metrics = None
    if labels and labels.exists():
        metrics = evaluate(result.verdicts, json.loads(labels.read_text(encoding="utf-8")))
    ood = run_probes(load_or_train(args.model), config)
    report = summarize(result.verdicts, result.latencies_ms, result.stats, metrics, ood)
    write_reports(report, result.verdicts, Path(args.out))
    print_summary(report)
    print(f"reports written to {Path(args.out).resolve()}")
    return report


def cmd_run(args) -> None:
    t0 = time.perf_counter()
    data_dir = Path(args.out) / "data"
    print(f"generating {args.calls:,} synthetic calls (seed {args.seed}, held-out phrasing)...")
    calls, labels = write_dataset(GenConfig(n_calls=args.calls, seed=args.seed), data_dir)
    print(f"  done in {time.perf_counter() - t0:.1f}s -> {calls}")
    _audit_file(calls, labels, args)
    print(f"end to end: {time.perf_counter() - t0:.1f}s")


def cmd_generate(args) -> None:
    calls, labels = write_dataset(
        GenConfig(n_calls=args.calls, seed=args.seed, split=args.split), Path(args.out))
    print(f"wrote {calls} and {labels}")


def cmd_audit(args) -> None:
    _audit_file(Path(args.calls), Path(args.labels) if args.labels else None, args)


def cmd_train(args) -> None:
    t0 = time.perf_counter()
    model = Models.train(seed=args.seed)
    model.save(Path(args.model))
    print(f"trained models in {time.perf_counter() - t0:.1f}s -> {args.model}")


def cmd_serve(args) -> None:
    import uvicorn

    from voiceguard.api import create_app

    uvicorn.run(create_app(model_path=Path(args.model), config_path=args.config),
                host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voiceguard", description="Voice agent call auditor")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out_default="out"):
        sp.add_argument("--out", default=out_default)
        sp.add_argument("--workers", type=int, default=default_workers())
        sp.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
        sp.add_argument("--config", default=None, help="JSON file overriding AuditConfig")

    sp = sub.add_parser("run", help="generate sample data, audit it, report")
    sp.add_argument("--calls", type=int, default=100_000)
    sp.add_argument("--seed", type=int, default=7)
    common(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("generate", help="write a synthetic dataset")
    sp.add_argument("--calls", type=int, default=10_000)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--split", choices=["train", "heldout"], default="heldout")
    sp.add_argument("--out", default="out/data")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("audit", help="audit a JSONL file of calls")
    sp.add_argument("calls")
    sp.add_argument("--labels", default=None)
    common(sp)
    sp.set_defaults(func=cmd_audit)

    sp = sub.add_parser("train", help="train the abuse and intent models")
    sp.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("serve", help="run the HTTP API")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    sp.add_argument("--config", default=None)
    sp.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    args.func(args)
