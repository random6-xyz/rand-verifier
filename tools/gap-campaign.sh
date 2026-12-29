#!/usr/bin/env bash
# Run the runtime GAP finder over a bytecode corpus or a generated campaign.
#
# usage:
#   tools/gap-campaign.sh --corpus <dir> --out <dir> [options]
#   tools/gap-campaign.sh --selftest <selftest-corpus-dir> --out <dir> [options]
#   tools/gap-campaign.sh --gen --seed N --iters M --out <dir> [options]
#
# corpus mode runs gap_find on every bytecode fixture in <dir> (each fixture
# goes to <out>/findings/<name>/). selftest mode reads manifest.jsonl and runs
# only programs whose selftest expectation is ACCEPT/VERBOSE_ACCEPT, using the
# manifest prog_type and --assume-accept (the selftest expectation is the
# kernel ground truth). gen mode delegates to the gap_campaign binary.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAP_REPORT="$ROOT/tools/gap-report.sh"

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
GAP_FIND="$BIN_DIR/gap_find"
GAP_CAMPAIGN="$BIN_DIR/gap_campaign"

MODE=""
INPUT=""
OUT="fuzz-out/gap-campaign"
SEED="1"
MAX_ENUM="128"
FUZZ_ITERS="200"
EXTRA=()

while [ $# -gt 0 ]; do
    case "$1" in
        --corpus) MODE=corpus; INPUT="$2"; shift 2 ;;
        --selftest) MODE=selftest; INPUT="$2"; shift 2 ;;
        --gen) MODE=gen; shift ;;
        --seed) SEED="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --max-enum) MAX_ENUM="$2"; shift 2 ;;
        --fuzz-iters) FUZZ_ITERS="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,16p' "$0"; exit 0 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

if [ -z "$MODE" ]; then
    echo "error: one of --corpus/--selftest/--gen is required" >&2
    exit 3
fi
mkdir -p "$OUT/findings"

if [ "$MODE" = "gen" ]; then
    ITERS="500"
    for ((i=0; i<${#EXTRA[@]}; i++)); do
        if [ "${EXTRA[$i]}" = "--iters" ]; then ITERS="${EXTRA[$((i+1))]}"; fi
    done
    "$GAP_CAMPAIGN" --seed "$SEED" --iters "$ITERS" \
        --max-enum "$MAX_ENUM" --fuzz-iters "$FUZZ_ITERS" \
        --out-dir "$OUT" "${EXTRA[@]}"
    "$GAP_REPORT" "$OUT"
    exit 0
fi

if [ -z "$INPUT" ] || [ ! -d "$INPUT" ]; then
    echo "error: input directory '$INPUT' does not exist" >&2
    exit 2
fi

run_one() {
    local file="$1" name="$2" prog_type="$3"
    local args=("$file" --max-enum "$MAX_ENUM" --fuzz-iters "$FUZZ_ITERS" \
        --seed "$SEED" --quiet --out-dir "$OUT/findings/$name")
    if [ -n "$prog_type" ]; then args+=(--prog-type "$prog_type"); fi
    # The selftest corpus expectation is the kernel ground truth, so selftest
    # mode judges with the mock accepting verifier instead of the host kernel.
    if [ "$MODE" = "selftest" ]; then args+=(--assume-accept); fi
    "$GAP_FIND" "${args[@]}" "${EXTRA[@]}" || true
}

if [ "$MODE" = "selftest" ]; then
    if [ ! -f "$INPUT/manifest.jsonl" ]; then
        echo "error: $INPUT/manifest.jsonl not found" >&2
        exit 2
    fi
    python3 - "$INPUT" <<'PY' > /tmp/rv-gap-selftest-jobs.tsv
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for line in (root / "manifest.jsonl").read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("expected") not in ("ACCEPT", "VERBOSE_ACCEPT"):
        continue
    # Rows with fixups keep unresolved relocations (map fd 0), so replaying
    # them raw makes the kernel reject them; gap_mine::load_selftest skips
    # exactly these rows too.
    if row.get("fixups") or []:
        continue
    prog = root / "programs" / f"{row['id']}.bin"
    if prog.exists():
        print(f"{prog}\t{row['id']}\t{row.get('prog_type') or ''}")
PY
    while IFS=$'\t' read -r file name prog_type; do
        [ -n "$file" ] || continue
        run_one "$file" "$name" "$prog_type"
    done < /tmp/rv-gap-selftest-jobs.tsv
else
    while IFS= read -r file; do
        name="$(basename "$file")"
        run_one "$file" "$name" ""
    done < <(find "$INPUT" -maxdepth 1 -type f ! -name '*.maps' ! -name '*.json' | sort)
fi

"$GAP_REPORT" "$OUT"
