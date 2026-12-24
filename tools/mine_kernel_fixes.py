#!/usr/bin/env python3
"""Mine a kernel git history for verifier-related fix commits (#P1-3).

The Linux BPF selftests are not the only regression corpus: commits that
carry ``Fixes:``/``syzbot``/``CVE``/``Reported-by`` markers often link to a
kernel verifier bug and its reproducer.  This tool scans a local git
repository (never the network) for commits whose message mentions BPF or
the verifier and at least one of those fix markers, and emits deterministic
JSONL rows:

    {"sha": ..., "subject": ..., "author": ..., "author_date": ...,
     "fixes": [{"sha": ..., "subject": ...}], "cves": [...],
     "syzbot": [...], "reported_by": [...], "markers": [...],
     "files": [...]}

Usage:

    python3 tools/mine_kernel_fixes.py --repo <linux-tree>
    python3 tools/mine_kernel_fixes.py --repo <linux-tree> --limit 50 \\
        --since 2024-01-01 --out /tmp/verifier-fixes.jsonl
    python3 tools/mine_kernel_fixes.py --repo <linux-tree> --json

``--repo`` defaults to the current directory only when it looks like a
kernel tree (Makefile with VERSION plus include/linux or kernel/bpf).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FIXES_RE = re.compile(r"^\s*Fixes:\s*([0-9a-fA-F]{6,40})\b(.*)$", re.M)
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.I)
SYZBOT_WORD_RE = re.compile(r"\bsyzbot\b", re.I)
SYZBOT_REF_RE = re.compile(
    r"https?://\S*syzkaller\.appspot\.com\S*"
    r"|[\w.+-]*syzbot[+\w.-]*@[\w.-]+",
    re.I,
)
REPORTED_RE = re.compile(r"^\s*Reported-by:\s*(.+?)\s*$", re.M)
RELEVANT_RE = re.compile(r"bpf|verifier", re.I)
RECORD_SEP = "\x1e"
FIELD_SEP = "\x1f"


def is_kernel_repo(path: Path) -> bool:
    makefile = path / "Makefile"
    if not makefile.is_file():
        return False
    try:
        head = makefile.read_text(errors="replace")[:8192]
    except OSError:
        return False
    if not re.search(r"^VERSION\s*=", head, re.M):
        return False
    return (path / "include" / "linux").is_dir() or (path / "kernel" / "bpf").is_dir()


def extract_fixes(message: str) -> list[dict[str, str]]:
    fixes = []
    for match in FIXES_RE.finditer(message):
        fixes.append(
            {
                "sha": match.group(1).lower(),
                "subject": match.group(2).strip(),
            }
        )
    return fixes


def extract_syzbot(message: str) -> list[str]:
    refs: set[str] = set()
    for match in SYZBOT_REF_RE.finditer(message):
        ref = match.group(0).rstrip(".,;)>")
        if ref:
            refs.add(ref)
    if SYZBOT_WORD_RE.search(message) and not refs:
        refs.add("syzbot")
    return sorted(refs)


def extract_reported_by(message: str) -> list[str]:
    return sorted({match.group(1).strip() for match in REPORTED_RE.finditer(message)})


def build_markers(
    message: str,
    fixes: list[dict[str, str]],
    cves: list[str],
    syzbot: list[str],
    reported_by: list[str],
) -> list[str]:
    markers = []
    if fixes:
        markers.append("fixes")
    if cves or re.search(r"\bCVE\b", message, re.I):
        markers.append("cve")
    if syzbot or SYZBOT_WORD_RE.search(message):
        markers.append("syzbot")
    if reported_by:
        markers.append("reported-by")
    return sorted(markers)


def make_row(
    sha: str,
    author_date: str,
    author: str,
    subject: str,
    message: str,
    files: list[str],
) -> dict[str, object] | None:
    if not RELEVANT_RE.search(message):
        return None
    fixes = extract_fixes(message)
    cves = sorted({match.group(0).upper() for match in CVE_RE.finditer(message)})
    syzbot = extract_syzbot(message)
    reported_by = extract_reported_by(message)
    markers = build_markers(message, fixes, cves, syzbot, reported_by)
    if not markers:
        return None
    return {
        "sha": sha.lower(),
        "subject": subject,
        "author": author,
        "author_date": author_date,
        "fixes": fixes,
        "cves": cves,
        "syzbot": syzbot,
        "reported_by": reported_by,
        "markers": markers,
        "files": sorted(set(files)),
    }


def parse_git_log(text: str) -> list[dict[str, object]]:
    """Parse the custom ``git log`` stream produced by :func:`git_log_cmd`."""
    rows: list[dict[str, object]] = []
    for chunk in text.split(RECORD_SEP):
        if not chunk.strip():
            continue
        parts = chunk.split(FIELD_SEP)
        if len(parts) < 6:
            continue
        sha, author_date, author, subject, message = parts[:5]
        files = [
            line.strip()
            for line in FIELD_SEP.join(parts[5:]).splitlines()
            if line.strip()
        ]
        row = make_row(sha, author_date, author, subject, message, files)
        if row is not None:
            rows.append(row)
    return rows


def git_log_cmd(repo: Path, since: str | None = None) -> list[str]:
    # Build the format literally so FIELD_SEP/record markers stay visible.
    fmt = "%x1e%H%x1f%aI%x1f%an%x1f%s%x1f%B%x1f"
    cmd = [
        "git",
        "-C",
        str(repo),
        "log",
        "--no-merges",
        "--date=iso-strict",
        "--extended-regexp",
        "--regexp-ignore-case",
        "--grep=bpf|verifier",
        f"--format={fmt}",
        "--name-only",
    ]
    if since:
        cmd.append(f"--since={since}")
    return cmd


def run_git_log(repo: Path, since: str | None = None) -> str:
    cmd = git_log_cmd(repo, since)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git not found in PATH") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"git log exited {proc.returncode}"
        raise RuntimeError(detail)
    return proc.stdout


def resolve_repo(repo_arg: str | None) -> Path:
    if repo_arg is None:
        repo = Path.cwd()
        if not is_kernel_repo(repo):
            raise RuntimeError(
                "current directory is not a kernel tree "
                "(expected Makefile VERSION + include/linux or kernel/bpf); "
                "use --repo <path>"
            )
    else:
        repo = Path(repo_arg).expanduser()
        if not repo.is_dir():
            raise RuntimeError(f"repository path does not exist: {repo}")
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git not found in PATH") from exc
    if proc.returncode != 0 or proc.stdout.strip() != "true":
        detail = proc.stderr.strip() or "not a git work tree"
        raise RuntimeError(f"{repo}: {detail}")
    return repo


def render(rows: list[dict[str, object]], as_json: bool) -> str:
    if as_json:
        return json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if not rows:
        return ""
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        default=None,
        help="git kernel repository (default: cwd when it is a kernel tree)",
    )
    ap.add_argument("--out", type=Path, default=None, help="write output to this file")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum number of matching commits to emit (newest first)",
    )
    ap.add_argument("--since", default=None, help="passed to git log --since")
    ap.add_argument(
        "--json",
        action="store_true",
        help="emit one JSON array instead of JSONL",
    )
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be a positive integer")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        repo = resolve_repo(args.repo)
        text = run_git_log(repo, args.since)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    rows = parse_git_log(text)
    # Deterministic newest-first order even if git's traversal order ties.
    rows.sort(key=lambda row: (str(row["author_date"]), str(row["sha"])), reverse=True)
    if args.limit is not None:
        rows = rows[: args.limit]
    payload = render(rows, args.json)
    if args.out is not None:
        if args.out.parent and not args.out.parent.exists():
            args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
