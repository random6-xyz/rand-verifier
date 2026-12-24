#!/usr/bin/env bash
# Offline regression gate for the gap funnel summary contract and kernel
# columns.  Runs the legacy gap_campaign baseline (seed 1, 200 programs,
# --kernel none), then validates its summary.json with
# tools/validate_gap_funnel.py (and kernel.jsonl /
# precision-candidates.jsonl when a newer binary emits them).
#
# A previously recorded summary can be validated instead with
# --summary <path> [--kernel-jsonl <path>] [--precision-candidates <path>].
# No QEMU guest, root privilege or sudo is required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VALIDATOR="$ROOT/tools/validate_gap_funnel.py"
VALIDATE_SUMMARY=""
VALIDATE_KERNEL=""
VALIDATE_PRECISION=""
POSITIONAL=()

usage() {
    cat <<EOF
usage: $0 [--summary PATH [--kernel-jsonl PATH] [--precision-candidates PATH]] [OUT_DIR]
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --summary) VALIDATE_SUMMARY="${2:?--summary needs a path}"; shift 2 ;;
        --kernel-jsonl) VALIDATE_KERNEL="${2:?--kernel-jsonl needs a path}"; shift 2 ;;
        --precision-candidates) VALIDATE_PRECISION="${2:?--precision-candidates needs a path}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done

if [ -n "$VALIDATE_SUMMARY" ]; then
    args=("$VALIDATE_SUMMARY")
    if [ -n "$VALIDATE_KERNEL" ]; then
        args+=(--kernel-jsonl "$VALIDATE_KERNEL")
    fi
    if [ -n "$VALIDATE_PRECISION" ]; then
        args+=(--precision-candidates "$VALIDATE_PRECISION")
    fi
    python3 "$VALIDATOR" "${args[@]}"
    exit $?
fi

cd "$ROOT"
OUT="/tmp/rv-gap-funnel-baseline"
if [ "${#POSITIONAL[@]}" -gt 0 ]; then
    OUT="${POSITIONAL[0]}"
fi
rm -rf "$OUT"
mkdir -p "$OUT"

BIN_DIR="${GAP_BIN_DIR:-}"
if [ -z "$BIN_DIR" ]; then
    if [ -x target/release/gap_campaign ]; then
        BIN_DIR=target/release
    elif [ -x target/debug/gap_campaign ]; then
        BIN_DIR=target/debug
    else
        cargo build --bin gap_campaign >/dev/null
        BIN_DIR=target/debug
    fi
fi

"$BIN_DIR/gap_campaign" --seed 1 --iters 200 --max-enum 64 --fuzz-iters 100 \
    --kernel none --out-dir "$OUT/campaign" --quiet

summary="$OUT/campaign/summary.json"
[ -f "$summary" ] || {
    echo "error: gap_campaign did not write $summary" >&2
    exit 2
}

args=("$summary")
if [ -f "$OUT/campaign/kernel.jsonl" ]; then
    args+=(--kernel-jsonl "$OUT/campaign/kernel.jsonl")
fi
if [ -f "$OUT/campaign/precision-candidates.jsonl" ]; then
    args+=(--precision-candidates "$OUT/campaign/precision-candidates.jsonl")
fi
python3 "$VALIDATOR" "${args[@]}"

python3 - "$summary" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
accepted = summary.get("mini_accepted", 0)
violations = summary.get("violations", 0)
print(
    "gap funnel baseline: "
    f"programs={summary.get('programs')} accepted={accepted} "
    f"violations={violations} kernel={summary.get('kernel', 'unset')} "
    f"funnel={summary.get('funnel', 'legacy')}"
)
if accepted < 50:
    print("error: unexpectedly few mini-accepted programs", file=sys.stderr)
    sys.exit(1)
if violations:
    print("error: runtime violations on accepted programs (see findings/)", file=sys.stderr)
    sys.exit(1)

# P2-2 contract: the funnel emits the KPI block and the finding-status
# counters in every mode; the validator above already cross-checks them.
kpi = summary.get("kpi")
if not isinstance(kpi, dict):
    print("error: summary has no P2-2 kpi block", file=sys.stderr)
    sys.exit(1)
if not isinstance(summary.get("by_status"), dict):
    print("error: summary has no P2-2 by_status block", file=sys.stderr)
    sys.exit(1)
if not isinstance(summary.get("by_signature"), dict):
    print("error: summary has no P2-2 by_signature block", file=sys.stderr)
    sys.exit(1)
ms = kpi.get("input_search_ms_per_candidate")
print(
    "gap funnel kpi: "
    f"kernel_accept_yield={kpi.get('kernel_accept_yield')} "
    f"confirmation_ratio={kpi.get('confirmation_ratio')} "
    f"input_search_secs={kpi.get('input_search_secs')} "
    f"search_ms_per_candidate={ms} "
    f"by_status={summary.get('by_status')}"
)
PY
