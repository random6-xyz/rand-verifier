#!/usr/bin/env bash
# Regression gate for the verifier claim oracle:
#   1. run gap_find --assume-accept --privileged --claim-oracle --no-fuzz
#      over every accept-corpus fixture;
#   2. a known-good ACCEPT fixture must not produce a claim-mismatch finding
#      (gap_find exit 1) or an error;
#   3. every JSON report is validated with tools/validate_claim_report.py
#      (claim_violation schema, if present, must be complete and well typed).
#
# No QEMU guest or sudo is required.  If the built gap_find does not yet
# support --claim-oracle this gate fails closed with an explicit error.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VALIDATOR="$ROOT/tools/validate_claim_report.py"

usage() {
    cat <<EOF
usage: $0 [OUT_DIR]
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -*) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
        *) OUT="$1"; shift ;;
    esac
done

cd "$ROOT"
OUT="${OUT:-/tmp/rv-claim-baseline}"
rm -rf "$OUT"
mkdir -p "$OUT/reports"

BIN_DIR="${GAP_BIN_DIR:-}"
if [ -z "$BIN_DIR" ]; then
    if [ -x target/release/gap_find ]; then
        BIN_DIR=target/release
    elif [ -x target/debug/gap_find ]; then
        BIN_DIR=target/debug
    else
        cargo build --bin gap_find >/dev/null
        BIN_DIR=target/debug
    fi
fi
GAP_FIND="$BIN_DIR/gap_find"
[ -x "$GAP_FIND" ] || {
    echo "error: gap_find binary not found at $GAP_FIND" >&2
    exit 2
}


fail=0
checked=0
for f in tests/programs/accept/*; do
    [ -f "$f" ] || continue
    case "$f" in
        *.maps|*.json) continue ;;
    esac
    name="$(basename "$f")"
    report="$OUT/reports/$name.json"
    stderr_file="$OUT/reports/$name.stderr"
    checked=$((checked + 1))
    if "$GAP_FIND" "$f" --assume-accept --privileged --claim-oracle \
        --no-fuzz --max-enum 64 --json \
        >"$report" 2>"$stderr_file"; then
        code=0
    else
        code=$?
    fi

    if [ "$code" -gt 1 ]; then
        echo "error: gap_find failed on $f (exit $code)" >&2
        if [ -s "$stderr_file" ]; then
            head -n 5 "$stderr_file" >&2
        fi
        if grep -qiE 'claim-oracle|unknown flag|unknown argument|unexpected argument' "$stderr_file" 2>/dev/null; then
            echo "error: gap_find does not support --claim-oracle in this build ($GAP_FIND)" >&2
        fi
        exit 2
    elif [ "$code" -eq 1 ]; then
        echo "error: accept fixture flagged by claim oracle: $f" >&2
        head -n 20 "$report" >&2 || true
        fail=1
    fi

    if ! python3 "$VALIDATOR" "$report"; then
        echo "error: invalid claim report for $f" >&2
        fail=1
    fi
done

if [ "$checked" -eq 0 ]; then
    echo "error: no accept-corpus fixtures found under tests/programs/accept" >&2
    exit 2
fi
[ "$fail" -eq 0 ]
echo "claim baseline: $checked accept fixtures clean"
