"""Command line interface: demo on synthetic data, or compare two CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from . import sample
from .monitor import compare_datasets
from .report import to_json, to_markdown, windowed_to_json, windowed_to_markdown
from .windowed import windowed_drift


def _coerce(value: str) -> Any:
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def read_csv(path: str) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {key: _coerce(val) for key, val in row.items()}
            for row in csv.DictReader(fh)
        ]


def _emit(report, args) -> int:
    text = to_json(report) if args.format == "json" else to_markdown(report)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} (verdict: {report.verdict})")
    else:
        print(text)
    if args.fail_on_drift and report.verdict == "drift":
        return 2
    return 0


def _emit_windowed(report, args) -> int:
    text = (windowed_to_json(report) if args.format == "json"
            else windowed_to_markdown(report))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} (verdict: {report.overall_verdict})")
    else:
        print(text)
    # Any drifted window fails the gate; sustained_drift in the report
    # is the triage signal for "blip vs moved distribution".
    if args.fail_on_drift and report.overall_verdict == "drift":
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ml-drift-monitor")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run on seeded synthetic data")
    demo.add_argument("--rows", type=int, default=1000)
    demo.add_argument("--seed", type=int, default=42)

    compare = sub.add_parser("compare", help="compare two CSV files")
    compare.add_argument("reference")
    compare.add_argument("current")
    compare.add_argument("--format", choices=["markdown", "json"], default="markdown")
    compare.add_argument("--out", help="write report to this file")
    compare.add_argument("--fail-on-drift", action="store_true",
                         help="exit 2 when verdict is drift (CI gate)")
    compare.add_argument("--window-size", type=int, default=None,
                         help="compare consecutive windows of this many current "
                              "rows against the reference (drift timeline)")
    compare.add_argument("--sustained-windows", type=int, default=2,
                         help="consecutive drift windows that count as sustained "
                              "(with --window-size)")

    args = parser.parse_args(argv)

    if args.command == "demo":
        reference = sample.generate(args.rows, seed=args.seed)
        stable = sample.generate(args.rows, seed=args.seed + 1)
        drifted = sample.generate(args.rows, seed=args.seed + 2, drift=True)
        print("Synthetic demo data (seeded, fictional subscription dataset).\n")
        print("## Same distribution (expect: stable)\n")
        print(to_markdown(compare_datasets(reference, stable)))
        print("## Injected drift (expect: drift)\n")
        print(to_markdown(compare_datasets(reference, drifted)))
        return 0

    reference, current = read_csv(args.reference), read_csv(args.current)
    if args.window_size is not None:
        try:
            windowed = windowed_drift(
                reference, current, window_size=args.window_size,
                sustained_windows=args.sustained_windows,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return _emit_windowed(windowed, args)
    return _emit(compare_datasets(reference, current), args)


if __name__ == "__main__":
    sys.exit(main())
