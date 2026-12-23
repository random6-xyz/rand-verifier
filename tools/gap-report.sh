#!/usr/bin/env bash
# Summarize runtime-GAP findings produced by gap_find / gap_campaign.
#
# usage: tools/gap-report.sh <campaign-out-dir>
#
# Reads every report.json under the directory (gap_find --out-dir layout and
# gap_campaign findings/ layout both work) plus summary.json when present.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 <campaign-out-dir>" >&2
    exit 3
fi

python3 - "$1" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
if not root.exists():
    print(f"error: {root} does not exist", file=sys.stderr)
    sys.exit(2)

reports = []
for p in sorted(root.rglob("report.json")):
    try:
        reports.append((p, json.loads(p.read_text())))
    except Exception as exc:  # noqa: BLE001
        print(f"warning: cannot parse {p}: {exc}", file=sys.stderr)

summary_path = root / "summary.json"
if summary_path.exists():
    try:
        summary = json.loads(summary_path.read_text())
        print("campaign summary:")
        for key in (
            "seed", "iters", "programs", "mini_accepted", "mini_rejected",
            "kernel_accept", "kernel_reject", "kernel_skipped",
            "no_gap_found", "violations", "unsupported", "inconclusive",
            "inputs_tried",
        ):
            if key in summary:
                print(f"  {key}: {summary[key]}")
    except Exception as exc:  # noqa: BLE001
        print(f"warning: cannot parse {summary_path}: {exc}", file=sys.stderr)

verdicts = Counter()
classes = Counter()
causes = Counter()
confirmations = Counter()
findings = []
for path, rep in reports:
    v = rep.get("verdict", "?")
    verdicts[v] += 1
    confirmations[rep.get("confirmation", "?")] += 1
    violation = rep.get("violation")
    if isinstance(violation, dict) and "class" in violation:
        classes[f"{violation['class']} {violation.get('class_name', '')}".strip()] += 1
        causes[violation.get("root_cause", "unknown")] += 1
    if rep.get("is_finding"):
        pc = violation.get("pc") if isinstance(violation, dict) else None
        findings.append((path, v, violation.get("class") if isinstance(violation, dict) else None,
                         violation.get("root_cause") if isinstance(violation, dict) else None, pc))

print(f"\nreports: {len(reports)}")
for label, counter in (
    ("verdict", verdicts),
    ("class", classes),
    ("root_cause", causes),
    ("confirmation", confirmations),
):
    if counter:
        print(f"{label} breakdown:")
        for key, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {count:>5}  {key}")

if findings:
    print("\nfindings:")
    for path, verdict, cls, cause, pc in findings:
        print(f"  {verdict:<24} {cls or '-':<3} {cause or '-':<20} pc={pc}  {path.parent}")
else:
    print("\nfindings: none")
PY
