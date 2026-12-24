#!/usr/bin/env bash
# Offline validation gate for a flag-matrix JSONL artifact (or directory of
# JSONL files produced per flag combination by tools/guest_replay.py).
#
# Live collection is done by looping tools/guest_replay.py --flags <spec>
# over the desired combinations and passing the resulting JSONL files (or
# their directory) here; this wrapper only validates and gates them, so it
# needs no QEMU guest, root privilege or sudo.
#
# usage: tools/check-flag-matrix.sh [options] <matrix.jsonl|dir> [...]
#          --known-good-ids <ids-or-file>
#          --known-good-ids-file <path>
#          --baseline-all-accept
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VALIDATOR="$ROOT/tools/validate_flag_matrix.py"

usage() {
    cat <<EOF
usage: $0 [--known-good-ids IDS_OR_FILE] [--known-good-ids-file PATH]
          [--baseline-all-accept] <matrix.jsonl|dir> [...]
EOF
}

ARGS=()
POSITIONAL=()
while [ $# -gt 0 ]; do
    case "$1" in
        --known-good-ids) ARGS+=(--known-good-ids "${2:?--known-good-ids needs a value}"); shift 2 ;;
        --known-good-ids-file) ARGS+=(--known-good-ids-file "${2:?--known-good-ids-file needs a path}"); shift 2 ;;
        --baseline-all-accept|--all-accept) ARGS+=(--baseline-all-accept); shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done

if [ "${#POSITIONAL[@]}" -eq 0 ]; then
    DEFAULT_DIR="${FLAG_MATRIX_DIR:-/tmp/rv-flag-matrix}"
    if [ -d "$DEFAULT_DIR" ]; then
        POSITIONAL+=("$DEFAULT_DIR")
    else
        echo "error: no matrix JSONL or directory supplied" >&2
        usage >&2
        exit 2
    fi
fi

if [ "${#ARGS[@]}" -gt 0 ]; then
    python3 "$VALIDATOR" "${ARGS[@]}" "${POSITIONAL[@]}"
else
    python3 "$VALIDATOR" "${POSITIONAL[@]}"
fi
