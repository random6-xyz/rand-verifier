#!/usr/bin/env python3
"""Validate a ``replay --kernel-column`` JSONL file and its provenance (#175).

A kernel column recorded through the QEMU guest (``tools/guest_replay.py``,
#168) has one JSON object per kernel verdict.  Infrastructure failures are
not verdicts and must never appear as rows.  Every row carries the schema:

    {
        "id": "<corpus id>",
        "verdict": "ACCEPT" | "REJECT",
        "message": "<string>" | null,        # optional key/type check
        "insn_idx": <non-negative integer>,  # optional
        "kernel_commit": "<7-40 hex chars>",
        "kernel_version": "<non-empty string>",
        "kernel_release": "<non-empty string>"
    }

Extra fields (``errno``, ``prog_type``, ``caps``, ``use_unpriv``, ...) are
allowed so the recorded artifact stays forward-compatible with the producer.
The optional ``nr_cpu_ids`` field records the guest CPU count (#203): the
kernel bounds bpf_get_smp_processor_id (helper 8) to ``[0, nr_cpu_ids - 1]``,
so when present it must be a positive integer (or null) and agree across
rows. A column must come from a single kernel: provenance is required on
every row and must agree across rows.  ``--expected-kernel-commit`` and
``--expected-kernel-version`` pin the recorded provenance to a known image.

The tool uses only the Python standard library and performs no privileged
operation.  Exit status: 0 on a valid column, 1 on validation errors, 2 on
CLI/I-O errors.

Usage:

    python3 tools/validate_kernel_column.py /tmp/kernel-column.jsonl \\
        --expected-kernel-commit a30c772627b2ef4bc715332b1b04938a914556cd \\
        --expected-kernel-version 7.2.0-rc6
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

PROVENANCE_FIELDS = ("kernel_commit", "kernel_version", "kernel_release")
VALID_VERDICTS = ("ACCEPT", "REJECT")
COMMIT_RE = re.compile(r"[0-9a-fA-F]{7,40}")
LINUX_VERSION_RE = re.compile(r"Linux version\s+(\S+)")


def _reject_constant(token: str) -> None:
    """Reject NaN/Infinity: they are accepted by json.loads but not JSON."""
    raise ValueError(f"non-standard JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _has_control(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def commit_matches(actual: str, expected: str) -> bool:
    """Match two commit ids; an abbreviated and full SHA may be prefixes."""
    a = actual.strip().lower()
    e = expected.strip().lower()
    if not a or not e:
        return False
    if a == e:
        return True
    if COMMIT_RE.fullmatch(a) and COMMIT_RE.fullmatch(e):
        return a.startswith(e) or e.startswith(a)
    return False


def version_matches(
    kernel_version: str, kernel_release: str | None, expected: str
) -> bool:
    """Match an expected version against the recorded version/release.

    ``kernel_version`` may be a bare version string or a full
    ``/proc/version`` line (``Linux version <release> (...)``); both forms
    match the expected version.
    """
    wanted = expected.strip()
    if not wanted:
        return False
    version = kernel_version.strip()
    if version == wanted:
        return True
    match = LINUX_VERSION_RE.search(version)
    if match and match.group(1) == wanted:
        return True
    if kernel_release is not None and kernel_release.strip() == wanted:
        return True
    return False


def validate_lines(
    lines: Iterable[str],
    *,
    source: str = "<kernel-column>",
    expected_kernel_commit: str | None = None,
    expected_kernel_version: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate JSONL lines; returns (parsed rows, error messages)."""
    errors: list[str] = []
    rows: list[dict[str, Any]] = []

    expected_commit = (
        expected_kernel_commit.strip()
        if expected_kernel_commit is not None
        else None
    )
    expected_version = (
        expected_kernel_version.strip()
        if expected_kernel_version is not None
        else None
    )
    if expected_kernel_commit is not None and not expected_commit:
        errors.append(f"{source}: expected kernel commit must not be empty")
    if expected_kernel_version is not None and not expected_version:
        errors.append(f"{source}: expected kernel version must not be empty")

    seen_ids: dict[str, int] = {}
    first_provenance: dict[str, tuple[str, int]] = {}
    reported_mismatches: set[tuple[str, str]] = set()
    first_nr_cpu_ids: tuple[int, int] | None = None

    for lineno, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            continue
        prefix = f"{source}:{lineno}"
        try:
            obj = json.loads(
                raw_line,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except json.JSONDecodeError as exc:
            errors.append(f"{prefix}: invalid JSON: {exc}")
            continue
        except ValueError as exc:
            errors.append(f"{prefix}: invalid JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(
                f"{prefix}: row must be a JSON object, got {type(obj).__name__}"
            )
            continue
        rows.append(obj)

        row_id = obj.get("id")
        if "id" not in obj:
            errors.append(f"{prefix}: missing required field 'id'")
        elif not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"{prefix}: field 'id' must be a non-empty string")
        elif _has_control(row_id):
            errors.append(f"{prefix}: field 'id' contains control characters")
        elif row_id in seen_ids:
            errors.append(
                f"{prefix}: duplicate id {row_id!r} "
                f"(first seen on line {seen_ids[row_id]})"
            )
        else:
            seen_ids[row_id] = lineno

        if "verdict" not in obj:
            errors.append(f"{prefix}: missing required field 'verdict'")
        else:
            verdict = obj["verdict"]
            if not isinstance(verdict, str) or verdict not in VALID_VERDICTS:
                errors.append(
                    f"{prefix}: invalid verdict {verdict!r} "
                    "(expected ACCEPT or REJECT)"
                )

        if (
            "message" in obj
            and obj["message"] is not None
            and not isinstance(obj["message"], str)
        ):
            errors.append(f"{prefix}: field 'message' must be a string or null")

        if "insn_idx" in obj and obj["insn_idx"] is not None:
            insn_idx = obj["insn_idx"]
            if (
                isinstance(insn_idx, bool)
                or not isinstance(insn_idx, int)
                or insn_idx < 0
            ):
                errors.append(
                    f"{prefix}: field 'insn_idx' must be a non-negative integer"
                )

        # optional guest CPU count (#203): positive integer or null
        if "nr_cpu_ids" in obj and obj["nr_cpu_ids"] is not None:
            nr_cpu_ids = obj["nr_cpu_ids"]
            if (
                isinstance(nr_cpu_ids, bool)
                or not isinstance(nr_cpu_ids, int)
                or nr_cpu_ids < 1
            ):
                errors.append(
                    f"{prefix}: field 'nr_cpu_ids' must be a positive integer "
                    "or null"
                )
            elif first_nr_cpu_ids is None:
                first_nr_cpu_ids = (nr_cpu_ids, lineno)
            elif nr_cpu_ids != first_nr_cpu_ids[0]:
                errors.append(
                    f"{prefix}: nr_cpu_ids mismatch: {nr_cpu_ids} differs "
                    f"from line {first_nr_cpu_ids[1]} ({first_nr_cpu_ids[0]})"
                )

        provenance: dict[str, str] = {}
        for field in PROVENANCE_FIELDS:
            if field not in obj:
                errors.append(
                    f"{prefix}: missing required provenance field {field!r}"
                )
                continue
            value = obj[field]
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{prefix}: provenance field {field!r} must be a "
                    "non-empty string"
                )
                continue
            if _has_control(value):
                errors.append(
                    f"{prefix}: provenance field {field!r} contains control "
                    "characters"
                )
                continue
            normalized = value.strip()
            if field == "kernel_commit" and not COMMIT_RE.fullmatch(normalized):
                errors.append(
                    f"{prefix}: malformed kernel_commit {normalized!r} "
                    "(expected 7-40 hexadecimal characters)"
                )
                continue
            provenance[field] = normalized

        if expected_commit and "kernel_commit" in provenance:
            actual = provenance["kernel_commit"]
            if not commit_matches(actual, expected_commit):
                key = ("kernel_commit", actual.lower())
                if key not in reported_mismatches:
                    reported_mismatches.add(key)
                    errors.append(
                        f"{prefix}: kernel_commit {actual!r} does not match "
                        f"expected {expected_commit!r}"
                    )

        if expected_version and "kernel_version" in provenance:
            actual_version = provenance["kernel_version"]
            actual_release = provenance.get("kernel_release")
            if not version_matches(actual_version, actual_release, expected_version):
                key = ("kernel_version", actual_version)
                if key not in reported_mismatches:
                    reported_mismatches.add(key)
                    errors.append(
                        f"{prefix}: kernel_version {actual_version!r} does not "
                        f"match expected {expected_version!r}"
                    )

        for field, value in provenance.items():
            if field not in first_provenance:
                first_provenance[field] = (value, lineno)
                continue
            first_value, first_line = first_provenance[field]
            if field == "kernel_commit":
                matches = commit_matches(value, first_value)
            else:
                matches = value == first_value
            if not matches:
                errors.append(
                    f"{prefix}: provenance mismatch: {field} {value!r} "
                    f"differs from line {first_line} ({first_value!r})"
                )

    if not rows:
        errors.append(f"{source}: no kernel-column rows found")
    return rows, errors


def validate_file(
    path: Path | str,
    *,
    expected_kernel_commit: str | None = None,
    expected_kernel_version: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read and validate one JSONL file; raises OSError when unreadable."""
    path = Path(path)
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [], [f"{path}: invalid UTF-8: {exc}"]
    if text.startswith("\ufeff"):
        return [], [f"{path}: unexpected UTF-8 byte-order mark"]
    return validate_lines(
        text.splitlines(),
        source=str(path),
        expected_kernel_commit=expected_kernel_commit,
        expected_kernel_version=expected_kernel_version,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a kernel-column JSONL file: schema, verdicts, unique "
            "ids and required kernel provenance."
        )
    )
    parser.add_argument(
        "column",
        nargs="?",
        type=Path,
        help="kernel-column JSONL file to validate",
    )
    parser.add_argument(
        "--column",
        "--input",
        dest="column_opt",
        type=Path,
        help="kernel-column JSONL file (alternative to the positional argument)",
    )
    parser.add_argument(
        "--expected-kernel-commit",
        "--kernel-commit",
        "--expected-commit",
        dest="expected_kernel_commit",
        default=None,
        help="pin the expected kernel commit (exact or abbreviated SHA)",
    )
    parser.add_argument(
        "--expected-kernel-version",
        "--kernel-version",
        "--expected-version",
        dest="expected_kernel_version",
        default=None,
        help="pin the expected kernel version/release",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.column is not None and args.column_opt is not None:
        parser.error(
            "specify the JSONL file either as a positional argument or with "
            "--column, not both"
        )
    path = args.column or args.column_opt
    if path is None:
        parser.error("a kernel-column JSONL file is required")

    try:
        rows, errors = validate_file(
            path,
            expected_kernel_commit=args.expected_kernel_commit,
            expected_kernel_version=args.expected_kernel_version,
        )
    except OSError as exc:
        print(f"kernel_column: error: cannot read {path}: {exc}", file=sys.stderr)
        return 2
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(
            f"kernel_column: {len(errors)} error(s) in {path}",
            file=sys.stderr,
        )
        return 1

    first = rows[0]
    print(
        f"kernel column ok: {len(rows)} rows in {path} "
        f"(kernel_commit={first['kernel_commit']}, "
        f"kernel_version={first['kernel_version']!r}, "
        f"kernel_release={first['kernel_release']!r})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
