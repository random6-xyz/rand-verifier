#!/usr/bin/env python3
"""Summarize a replay --json report by surface-gap category (#171).

`replay --json` records the surface-gap kind on every `surface-gap`
case (`cases[].surface_gap`) and aggregates them in
`summary.surface_gaps`. This script prints the per-category
breakdown, the committed baseline classification counts, and the top
files (or all cases for one kind with --kind).

Usage:
  python3 tools/surface-gaps.py --report /tmp/replay-report.json
  python3 tools/surface-gaps.py --report /tmp/replay-report.json \
      --baseline tools/replay-baseline.json
  python3 tools/surface-gaps.py --report /tmp/replay-report.json \
      --kind unknown-helper
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def surface_gap_breakdown(report: dict) -> tuple[Counter, dict[str, Counter]]:
    """Count surface-gap cases by `cases[].surface_gap` kind."""
    counts: Counter = Counter()
    files: dict[str, Counter] = defaultdict(Counter)
    for case in report.get("cases", []):
        if case.get("finding") != "surface-gap":
            continue
        # A report from before #171 lacks the per-case field; do not
        # silently fold those into "other".
        kind = case.get("surface_gap") or "unclassified"
        counts[kind] += 1
        files[kind][case.get("file", "?")] += 1
    return counts, files


def cases_of_kind(report: dict, kind: str) -> list[dict]:
    """Return the surface-gap cases in one category."""
    return [
        case
        for case in report.get("cases", [])
        if case.get("finding") == "surface-gap"
        and (case.get("surface_gap") or "unclassified") == kind
    ]


def format_breakdown(report: dict) -> str:
    counts, files = surface_gap_breakdown(report)
    lines = ["surface-gap breakdown (report):"]
    for kind, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        top = ", ".join(
            f"{name}:{n}" for name, n in files[kind].most_common(3)
        )
        lines.append(f"{count:>6}  {kind:<20}  {top}")
    lines.append(f"{sum(counts.values()):>6}  total")
    return "\n".join(lines)


def format_baseline_counts(baseline: dict) -> str:
    lines = ["baseline classification (tools/replay-baseline.json):"]
    for name, count in sorted(
        baseline.get("counts", {}).items(), key=lambda kv: (-kv[1], kv[0])
    ):
        lines.append(f"{count:>6}  {name}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        default="/tmp/replay.json",
        help="replay --json output (default /tmp/replay.json)",
    )
    parser.add_argument(
        "--baseline",
        help="baseline JSON whose classification counts should be printed first",
    )
    parser.add_argument(
        "--kind",
        help="print every case in this surface-gap category instead of the table",
    )
    args = parser.parse_args(argv)

    report = json.loads(Path(args.report).read_text())
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())
        print(format_baseline_counts(baseline))
        print()
    if args.kind:
        cases = cases_of_kind(report, args.kind)
        if not cases:
            print(f"no surface-gap cases of kind {args.kind!r}")
            return 1
        for case in cases:
            reason = case.get("mini_reason") or case.get("detail") or ""
            print(
                f"{case.get('id', '?')}\t{case.get('file', '?')}\t{reason}"
            )
        return 0
    print(format_breakdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
