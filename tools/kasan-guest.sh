#!/usr/bin/env bash
# tools/kasan-guest.sh — boot a KASAN-enabled bpf-next guest and capture
# its serial console to a log file (P1-4 confirmation tier).
#
# Uses the same asset/share conventions as tools/qemu-boot.sh, but writes
# serial output to a file instead of stdio so KASAN splats survive for
# triage. Runs without sudo (kvm group or TCG) and refuses lab/ paths.
#
# Usage:
#   tools/kasan-guest.sh [--kernel <bzImage>] [--rootfs <rootfs.cpio.gz>] \
#       [--share <dir>] [--log <file>] [--timeout <sec>]
#   tools/kasan-guest.sh --stop
#   DRY_RUN=1 tools/kasan-guest.sh ...
#
# Defaults: kernel $QEMU_ASSETS/bzImage-kasan, rootfs $QEMU_ROOTFS,
# share $QEMU_SHARE, log fuzz-out/kasan-guest-serial.log.

set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=tools/lib.sh
. ./tools/lib.sh

usage() {
    cat <<EOF
usage: $0 [options] | --stop

  --kernel <img>   KASAN bzImage (default: $QEMU_ASSETS/bzImage-kasan)
  --rootfs <img>   initramfs/rootfs cpio.gz (default: $QEMU_ROOTFS)
  --share <dir>    9p share directory (default: $QEMU_SHARE)
  --log <file>     serial log output (default: $CAMPAIGN_ROOT/kasan-guest-serial.log)
  --timeout <sec>  boot wait timeout (default: $QEMU_BOOT_TIMEOUT)
  --stop           stop the guest recorded in the KASAN pid file
  -h, --help       show this help

Environment: QEMU_BIN, QEMU_ASSETS, QEMU_MEM, QEMU_SMP, QEMU_BOOT_TIMEOUT,
KASAN_KERNEL_IMG, KASAN_QEMU_PID_FILE, DRY_RUN=1.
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

KERNEL="${KASAN_KERNEL_IMG:-$QEMU_ASSETS/bzImage-kasan}"
ROOTFS="$QEMU_ROOTFS"
SHARE="$QEMU_SHARE"
LOG="${KASAN_SERIAL_LOG:-$CAMPAIGN_ROOT/kasan-guest-serial.log}"
TIMEOUT="${KASAN_BOOT_TIMEOUT:-$QEMU_BOOT_TIMEOUT}"
PID_FILE="${KASAN_QEMU_PID_FILE:-$QEMU_ASSETS/kasan-qemu.pid}"
MODE="boot"

while [ $# -gt 0 ]; do
    case "$1" in
        --kernel)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            KERNEL="$2"
            shift 2
            ;;
        --kernel=*)
            KERNEL="${1#*=}"
            shift
            ;;
        --rootfs)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            ROOTFS="$2"
            shift 2
            ;;
        --rootfs=*)
            ROOTFS="${1#*=}"
            shift
            ;;
        --share)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            SHARE="$2"
            shift 2
            ;;
        --share=*)
            SHARE="${1#*=}"
            shift
            ;;
        --log)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            LOG="$2"
            shift 2
            ;;
        --log=*)
            LOG="${1#*=}"
            shift
            ;;
        --timeout)
            [ $# -ge 2 ] || { usage >&2; exit 2; }
            TIMEOUT="$2"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT="${1#*=}"
            shift
            ;;
        --stop)
            MODE="stop"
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

KERNEL="$(resolve_path "$KERNEL")"
ROOTFS="$(resolve_path "$ROOTFS")"
SHARE="$(resolve_path "$SHARE")"
LOG="$(resolve_path "$LOG")"
PID_FILE="$(resolve_path "$PID_FILE")"
assert_not_lab "$KERNEL"
assert_not_lab "$ROOTFS"
assert_not_lab "$SHARE"
assert_not_lab "$LOG"
assert_not_lab "$PID_FILE"

case "$TIMEOUT" in
    ''|*[!0-9]*) die "invalid timeout: $TIMEOUT" ;;
esac

# ---- stop mode ---------------------------------------------------------------
if [ "$MODE" = "stop" ]; then
    [ -f "$PID_FILE" ] || die "no KASAN qemu pid file: $PID_FILE"
    pid="$(cat "$PID_FILE")"
    say "stopping KASAN qemu guest pid $pid"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "    [dry-run] kill $pid"
        echo "    [dry-run] rm -f $PID_FILE"
    else
        kill "$pid" 2>/dev/null || true
        rm -f "$PID_FILE"
    fi
    exit 0
fi

# ---- asset checks ------------------------------------------------------------
[ -f "$KERNEL" ] || die "KASAN kernel image missing: $KERNEL — build it with tools/build-kasan-kernel.sh or pass --kernel"
[ -f "$ROOTFS" ] || die "rootfs missing: $ROOTFS — run 'tools/qemu-assets.sh -r <rootfs.cpio.gz>' or '--sample-initramfs'"
[ -d "$SHARE" ] || die "9p share missing: $SHARE — run 'tools/qemu-share.sh' first"
if [ "${DRY_RUN:-0}" != "1" ]; then
    command -v "$QEMU_BIN" >/dev/null 2>&1 \
        || die "qemu binary not found: $QEMU_BIN (set QEMU_BIN=...)"
    [ ! -f "$PID_FILE" ] \
        || die "KASAN guest already running (pid $(cat "$PID_FILE")) — stop it first: tools/kasan-guest.sh --stop"
fi

CMD_LINE="console=ttyS0 loglevel=7 panic=-1 nokaslr"
ACCEL="-accel tcg"
[ -r /dev/kvm ] && ACCEL="-enable-kvm"

QEMU_CMD=(
    "$QEMU_BIN"
    -kernel "$KERNEL"
    -initrd "$ROOTFS"
    -append "$CMD_LINE"
    -m "$QEMU_MEM" -smp "$QEMU_SMP"
    $ACCEL
    -display none
    -monitor none
    -serial "file:$LOG"
    -no-reboot
    -virtfs "local,path=$SHARE,mount_tag=host,security_model=none,id=host"
)

if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "    [dry-run] mkdir -p $(dirname "$LOG")"
    echo "    [dry-run] ${QEMU_CMD[*]}"
    echo "    [dry-run] pid file: $PID_FILE"
    exit 0
fi

ensure_dir "$(dirname "$LOG")"
ensure_dir "$(dirname "$PID_FILE")"
ensure_dir "$QEMU_ASSETS"
nohup "${QEMU_CMD[@]}" >/dev/null 2>&1 &
QPID=$!
echo "$QPID" > "$PID_FILE"
say "KASAN guest pid $QPID (serial log: $LOG, pid file: $PID_FILE)"

deadline=$(( $(date +%s) + TIMEOUT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
    if [ -f "$SHARE/guest-ready" ]; then
        say "guest ready ($SHARE/guest-ready present); serial log: $LOG"
        exit 0
    fi
    if ! kill -0 "$QPID" 2>/dev/null; then
        echo "--- serial log tail ---" >&2
        tail -n 40 "$LOG" >&2 || true
        rm -f "$PID_FILE"
        die "qemu exited during boot — see $LOG"
    fi
    sleep 1
done
echo "warning: guest-ready not seen within ${TIMEOUT}s; see $LOG" >&2
exit 1
