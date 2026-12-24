#!/usr/bin/env bash
# tools/build-kasan-kernel.sh — build a KASAN-enabled bpf-next bzImage
# for the P1-4 confirmation tier.
#
# The build runs as the current user (never sudo) and refuses lab/ paths.
# It applies tools/kernel/kasan.config on top of defconfig in an
# out-of-tree O=<out> build, so the kernel source tree is not modified.
#
# Usage:
#   tools/build-kasan-kernel.sh --tree <bpf-next-dir> [--out <dir>] [-j <n>]
#   KERNEL_TREE=<bpf-next-dir> KASAN_KERNEL_OUT=<dir> tools/build-kasan-kernel.sh
#   DRY_RUN=1 tools/build-kasan-kernel.sh --tree <dir> --out <dir>
#
# Result: <out>/arch/x86/boot/bzImage
# Next:   tools/kasan-guest.sh --kernel <out>/arch/x86/boot/bzImage

set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=tools/lib.sh
. ./tools/lib.sh

usage() {
    cat <<EOF
usage: $0 --tree <bpf-next-dir> [--out <dir>] [-j <jobs>]

  --tree <dir>   kernel source tree (or KERNEL_TREE env)
  --out <dir>    out-of-tree build directory (or KASAN_KERNEL_OUT env;
                 default: fuzz-out/kasan-kernel)
  -j, --jobs <n> parallel build jobs (default: nproc)
  -h, --help     show this help

Environment: KERNEL_TREE, KASAN_KERNEL_OUT, KASAN_BUILD_JOBS, MAKE, CC,
DRY_RUN=1 (print commands without executing them).
EOF
}

resolve_path() {
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "$1"
    else
        case "$1" in
            /*) printf '%s\n' "$1" ;;
            *) printf '%s/%s\n' "$PWD" "$1" ;;
        esac
    fi
}

TREE="${KERNEL_TREE:-}"
OUT="${KASAN_KERNEL_OUT:-$CAMPAIGN_ROOT/kasan-kernel}"
JOBS="${KASAN_BUILD_JOBS:-}"
MAKE="${MAKE:-make}"
KERNEL_CC="${CC:-gcc}"
CONFIG_SRC="$PROJECT_ROOT/tools/kernel/kasan.config"

while [ $# -gt 0 ]; do
    case "$1" in
        --tree)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            TREE="$2"
            shift 2
            ;;
        --tree=*)
            TREE="${1#*=}"
            shift
            ;;
        --out)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            OUT="$2"
            shift 2
            ;;
        --out=*)
            OUT="${1#*=}"
            shift
            ;;
        -j|--jobs)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (see --help)"
            ;;
    esac
done

[ -n "$TREE" ] || die "missing kernel tree: pass --tree <bpf-next-dir> or set KERNEL_TREE"
[ -n "$OUT" ] || OUT="$CAMPAIGN_ROOT/kasan-kernel"
if [ -z "$JOBS" ]; then
    JOBS="$(nproc 2>/dev/null || echo 4)"
fi
case "$JOBS" in
    ''|*[!0-9]*) die "invalid jobs value: $JOBS" ;;
esac
[ "$JOBS" -ge 1 ] || die "jobs must be >= 1: $JOBS"

TREE="$(resolve_path "$TREE")"
OUT="$(resolve_path "$OUT")"
assert_not_lab "$TREE"
assert_not_lab "$OUT"

[ -f "$CONFIG_SRC" ] || die "KASAN config fragment missing: $CONFIG_SRC"
[ -d "$TREE" ] || die "kernel tree directory not found: $TREE"

if [ "${DRY_RUN:-0}" != "1" ]; then
    [ -f "$TREE/Makefile" ] || die "not a kernel tree (missing Makefile): $TREE"
    [ -x "$TREE/scripts/kconfig/merge_config.sh" ] \
        || die "missing scripts/kconfig/merge_config.sh in $TREE"
    command -v "$MAKE" >/dev/null 2>&1 \
        || die "make not found: $MAKE — install build-essential/make"
    command -v "$KERNEL_CC" >/dev/null 2>&1 \
        || die "C compiler not found: $KERNEL_CC — install gcc or set CC=clang"
fi

say "building KASAN kernel (out-of-tree, no sudo)"
echo "    tree:   $TREE"
echo "    out:    $OUT"
echo "    config: $CONFIG_SRC"
echo "    jobs:   $JOBS"

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "    [dry-run] mkdir -p $OUT"
else
    ensure_dir "$OUT"
fi

run cp "$CONFIG_SRC" "$OUT/kasan.config"

if [ ! -f "$OUT/.config" ]; then
    run "$MAKE" -C "$TREE" O="$OUT" defconfig
fi
run "$TREE/scripts/kconfig/merge_config.sh" -m -O "$OUT" "$OUT/.config" "$OUT/kasan.config"
run "$MAKE" -C "$TREE" O="$OUT" olddefconfig
run "$MAKE" -C "$TREE" O="$OUT" -j"$JOBS" bzImage

echo
if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "==> dry-run: would produce $OUT/arch/x86/boot/bzImage"
else
    echo "==> KASAN kernel image: $OUT/arch/x86/boot/bzImage"
    echo "    boot it with: tools/kasan-guest.sh --kernel $OUT/arch/x86/boot/bzImage"
fi
