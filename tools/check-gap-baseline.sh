#!/usr/bin/env bash
# Regression gate for the runtime GAP axis:
#   1. generated campaign (gap_campaign, seed 1, 200 programs) has zero
#      runtime violations on mini-accepted programs;
#   2. every accept-corpus fixture is clean under the runtime oracle
#      (--assume-accept --privileged --no-fuzz).
set -euo pipefail

BIN_DIR="${GAP_BIN_DIR:-}"
if [ -z "$BIN_DIR" ]; then
    if [ -x target/release/gap_find ]; then
        BIN_DIR=target/release
    elif [ -x target/debug/gap_find ]; then
        BIN_DIR=target/debug
    else
        cargo build --bin gap_find --bin gap_campaign >/dev/null
        BIN_DIR=target/debug
    fi
fi
OUT="${1:-/tmp/rv-gap-baseline}"
rm -rf "$OUT"
mkdir -p "$OUT"

"$BIN_DIR/gap_campaign" --seed 1 --iters 200 --max-enum 64 --fuzz-iters 100 \
    --out-dir "$OUT/campaign" --quiet

python3 - "$OUT/campaign/summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
violations = summary.get("violations", 0)
accepted = summary.get("mini_accepted", 0)
print(f"gap baseline campaign: programs={summary.get('programs')} accepted={accepted} violations={violations}")
if accepted < 50:
    print("error: unexpectedly few mini-accepted programs", file=sys.stderr)
    sys.exit(1)
if violations:
    print("error: runtime violations on accepted programs (see findings/)", file=sys.stderr)
    sys.exit(1)
PY

fail=0
checked=0
for f in tests/programs/accept/*; do
    [ -f "$f" ] || continue
    case "$f" in *.maps|*.json) continue ;; esac
    out="$("$BIN_DIR/gap_find" "$f" --assume-accept --privileged --no-fuzz \
        --max-enum 64 --quiet --json)" && code=0 || code=$?
    checked=$((checked + 1))
    if [ "$code" -eq 1 ]; then
        echo "error: accept fixture flagged as a runtime GAP: $f" >&2
        echo "$out" >&2
        fail=1
    elif [ "$code" -ne 0 ]; then
        echo "error: gap_find failed on $f (exit $code)" >&2
        fail=1
    fi
done
echo "gap baseline accept corpus: $checked fixtures clean"
[ "$fail" -eq 0 ]
