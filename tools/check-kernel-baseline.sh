#!/usr/bin/env bash
# tools/check-kernel-baseline.sh — verify that the pinned bpf-next
# baseline in tools/kernel-baseline.env is what the corpus lock, CI
# workflow and tooling docs actually describe (#167).
#
# Checks:
#   * tools/selftest-corpus.lock kernel_commit == KERNEL_COMMIT
#   * every `git fetch ... origin <sha>` in .github/workflows/ci.yml
#     uses KERNEL_COMMIT
#   * tools/SELFTEST_REPLAY.md records the current KERNEL_VERSION and
#     commit prefix
#   * tooling docs and CI contain no other kernel SHA/version reference
#     unless the same or a nearby line labels it historical
#
# --remote additionally queries bpf-next master with git ls-remote and
# warns (non-fatally) when upstream has moved past the pinned commit.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/tools/kernel-baseline.env"
CHECK_REMOTE=0
BPF_NEXT_REMOTE="${BPF_NEXT_REMOTE:-https://git.kernel.org/pub/scm/linux/kernel/git/bpf/bpf-next.git}"

usage() {
    cat <<EOF
usage: $0 [--remote]

  --remote   also warn if bpf-next master has moved past the pinned commit
  -h, --help show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --remote) CHECK_REMOTE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[ -f "$ENV_FILE" ] || {
    echo "error: missing kernel baseline metadata: $ENV_FILE" >&2
    exit 1
}

# shellcheck source=tools/kernel-baseline.env
set -a
. "$ENV_FILE"
set +a

for var in KERNEL_COMMIT KERNEL_VERSION KERNEL_LABEL; do
    if [ -z "${!var:-}" ]; then
        echo "error: $ENV_FILE does not define $var" >&2
        exit 1
    fi
done

python3 - "$ROOT" "$KERNEL_COMMIT" "$KERNEL_VERSION" "$KERNEL_LABEL" <<'PY'
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
commit = sys.argv[2]
version = sys.argv[3]
label = sys.argv[4]
problems: list[str] = []

# ---- metadata sanity -------------------------------------------------------
if not re.fullmatch(r"[0-9a-f]{40}", commit):
    problems.append(f"KERNEL_COMMIT is not a 40-hex commit: {commit!r}")
if not version:
    problems.append("KERNEL_VERSION is empty")

# ---- corpus lock -----------------------------------------------------------
lock_path = root / "tools" / "selftest-corpus.lock"
if not lock_path.is_file():
    problems.append(f"missing corpus lock: {lock_path.relative_to(root)}")
else:
    try:
        lock = json.loads(lock_path.read_text())
    except json.JSONDecodeError as exc:
        problems.append(f"{lock_path.relative_to(root)} is not valid JSON: {exc}")
    else:
        lock_commit = lock.get("kernel_commit")
        if lock_commit != commit:
            problems.append(
                "corpus lock kernel_commit mismatch: "
                f"tools/selftest-corpus.lock={lock_commit!r} baseline={commit!r}"
            )

# ---- CI fetch commit -------------------------------------------------------
ci_path = root / ".github" / "workflows" / "ci.yml"
if not ci_path.is_file():
    problems.append("missing CI workflow: .github/workflows/ci.yml")
else:
    ci_text = ci_path.read_text()
    fetches = re.findall(
        r"git\s+fetch[^\n]*\borigin\s+([0-9a-f]{40})\b", ci_text
    )
    if not fetches:
        problems.append(
            ".github/workflows/ci.yml has no `git fetch ... origin <commit>` line"
        )
    for sha in fetches:
        if sha != commit:
            problems.append(
                "CI fetch commit mismatch: "
                f".github/workflows/ci.yml={sha!r} baseline={commit!r}"
            )

# ---- documentation references ---------------------------------------------
# Any kernel-like SHA (12 or 40 hex) or Linux version (7.4.0-rc7,
# 7.2.0-rc6-g...) in tooling docs/CI must either be the current baseline
# or be explicitly labelled historical; drift baseline provenance stays
# visible instead of being relabelled.
sha_re = re.compile(r"(?<![0-9A-Za-z_])([0-9a-f]{40}|[0-9a-f]{12})(?![0-9A-Za-z_])")
ver_re = re.compile(
    r"(?<![0-9A-Za-z_.])(\d+\.\d+\.\d+(?:-rc\d+)?(?:-g[0-9a-f]{12})?)(?![0-9A-Za-z_])"
)
historical_re = re.compile(r"histori(?:c|cal|y)", re.I)

doc_files: list[Path] = []
for path in [root / "README.md", root / "tools" / "lib.sh"]:
    if path.is_file():
        doc_files.append(path)
for pattern in (
    "tools/**/*.md",
    ".github/workflows/*.yml",
    ".github/workflows/*.yaml",
):
    doc_files.extend(sorted(root.glob(pattern)))

def is_tracked(path: Path) -> bool:
    """Skip ignored/local study docs when running in a git checkout."""
    if not (root / ".git").exists():
        return True
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", str(path.relative_to(root))],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


seen: set[Path] = set()
for path in doc_files:
    if path in seen or path == lock_path or path == root / "tools" / "kernel-baseline.env":
        continue
    seen.add(path)
    if not is_tracked(path):
        continue
    lines = path.read_text().splitlines()
    rel = path.relative_to(root)
    for i, line in enumerate(lines):
        # accept historical markers on the line or within two lines either side
        window = "\n".join(lines[max(0, i - 2) : i + 3])
        is_historical = bool(historical_re.search(window))
        for token in sha_re.findall(line):
            is_current = token == commit or commit.startswith(token)
            if not is_current and not is_historical:
                problems.append(
                    f"stale kernel SHA without historical label: "
                    f"{rel}:{i + 1}: {token} (baseline {commit[:12]})"
                )
        for token in ver_re.findall(line):
            is_current = token == version or token.startswith(version + "-g")
            if not is_current and not is_historical:
                problems.append(
                    f"stale kernel version without historical label: "
                    f"{rel}:{i + 1}: {token} (baseline {version})"
                )

# The current-baseline doc must record both the version and commit.
replay_doc = root / "tools" / "SELFTEST_REPLAY.md"
if not replay_doc.is_file():
    problems.append("missing documentation: tools/SELFTEST_REPLAY.md")
else:
    text = replay_doc.read_text()
    if version not in text:
        problems.append(
            f"tools/SELFTEST_REPLAY.md does not record current version {version}"
        )
    if commit[:12] not in text and commit not in text:
        problems.append(
            f"tools/SELFTEST_REPLAY.md does not record current commit {commit[:12]}"
        )

if problems:
    print("kernel baseline drift:", file=sys.stderr)
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    sys.exit(1)

print(f"kernel baseline ok: {label} ({commit})")
PY

if [ "$CHECK_REMOTE" = "1" ]; then
    remote_sha=""
    if remote_out=$(git ls-remote "$BPF_NEXT_REMOTE" refs/heads/master 2>/dev/null); then
        remote_sha="$(printf '%s\n' "$remote_out" | awk 'NR == 1 {print $1}')"
    fi
    if [ -z "$remote_sha" ]; then
        echo "warning: could not query remote bpf-next master at $BPF_NEXT_REMOTE" >&2
    elif [ "$remote_sha" = "$KERNEL_COMMIT" ]; then
        echo "remote bpf-next master matches pinned baseline ($remote_sha)"
    else
        echo "warning: remote bpf-next master has moved: pinned $KERNEL_COMMIT, remote $remote_sha" >&2
    fi
fi
