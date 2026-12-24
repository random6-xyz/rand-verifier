#!/usr/bin/env python3
"""Validate a ``gap_find --claim-oracle --json`` report.

A report produced with the claim oracle may carry a top-level
``claim_violation`` object describing a verifier/runtime claim mismatch.
Non-claim reports simply omit the field (or set it to null) and are valid
by default.  Use ``--require-claim`` when the artifact is expected to be a
claim-mismatch finding (for example a known claim-oracle fixture).

When present, ``claim_violation`` must be an object with exactly these
required typed fields (extra fields are allowed for forward compatibility):

    kind        == "claim-mismatch"
    class       in {"G7", "G3"}
    pc          non-negative integer
    reg         integer in 0..10
    claimed     JSON object
    actual      JSON object
    root_cause  non-empty string
    detail      non-empty string

Malformed or partial claim reports are rejected.  The tool uses only the
Python standard library and performs no privileged operation.

Exit status: 0 valid, 1 validation error, 2 I/O or CLI error.

Usage:

    python3 tools/validate_claim_report.py /tmp/report.json
    python3 tools/validate_claim_report.py /tmp/report.json --require-claim
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

VALID_CLASSES = ("G7", "G3")
REQUIRED_FIELDS = (
    "kind",
    "class",
    "pc",
    "reg",
    "claimed",
    "actual",
    "root_cause",
    "detail",
)


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def parse_json_text(text: str, source: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_claim_violation(claim: Any) -> list[str]:
    """Validate one claim_violation object; returns error strings."""
    errors: list[str] = []
    if not isinstance(claim, dict):
        return [
            "claim_violation must be a JSON object, "
            f"got {type(claim).__name__}"
        ]

    for field in REQUIRED_FIELDS:
        if field not in claim:
            errors.append(f"claim_violation missing required field: {field}")
        elif claim[field] is None:
            errors.append(f"claim_violation field {field!r} must not be null")

    if "kind" in claim and claim["kind"] is not None:
        if claim["kind"] != "claim-mismatch":
            errors.append(
                "claim_violation.kind must be 'claim-mismatch', "
                f"got {claim['kind']!r}"
            )

    if "class" in claim and claim["class"] is not None:
        if not isinstance(claim["class"], str) or claim["class"] not in VALID_CLASSES:
            errors.append(
                "claim_violation.class must be one of G7/G3, "
                f"got {claim['class']!r}"
            )

    if "pc" in claim and claim["pc"] is not None:
        pc = claim["pc"]
        if not _is_int(pc) or pc < 0:
            errors.append(
                f"claim_violation.pc must be a non-negative integer, got {pc!r}"
            )

    if "reg" in claim and claim["reg"] is not None:
        reg = claim["reg"]
        if not _is_int(reg) or not (0 <= reg <= 10):
            errors.append(
                f"claim_violation.reg must be an integer in 0..10, got {reg!r}"
            )

    for field in ("claimed", "actual"):
        if field in claim and claim[field] is not None:
            if not isinstance(claim[field], dict):
                errors.append(
                    f"claim_violation.{field} must be a JSON object, "
                    f"got {type(claim[field]).__name__}"
                )

    for field in ("root_cause", "detail"):
        if field in claim and claim[field] is not None:
            value = claim[field]
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"claim_violation.{field} must be a non-empty string, "
                    f"got {value!r}"
                )

    return errors


def validate_report(report: Any, *, require_claim: bool = False) -> list[str]:
    """Validate a parsed report object; returns error strings."""
    if not isinstance(report, dict):
        return [
            f"report must be a JSON object, got {type(report).__name__}"
        ]

    has_claim = "claim_violation" in report and report["claim_violation"] is not None
    if not has_claim:
        if require_claim:
            return ["missing required claim_violation object"]
        return []
    return validate_claim_violation(report["claim_violation"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the claim_violation schema in gap_find JSON reports."
        )
    )
    parser.add_argument(
        "reports",
        nargs="+",
        type=Path,
        help="report.json file(s) to validate",
    )
    parser.add_argument(
        "--require-claim",
        action="store_true",
        help="fail unless the report contains a valid claim_violation object",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    errors: list[str] = []
    for path in args.reports:
        try:
            text = path.read_text()
        except OSError as exc:
            print(
                f"validate_claim_report: error: cannot read {path}: {exc}",
                file=sys.stderr,
            )
            return 2
        try:
            report = parse_json_text(text, str(path))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        for error in validate_report(report, require_claim=args.require_claim):
            errors.append(f"{path}: {error}")

    if errors:
        for error in errors:
            print(f"validate_claim_report: error: {error}", file=sys.stderr)
        return 1

    print(
        "validate_claim_report: ok "
        f"reports={len(args.reports)} require_claim={args.require_claim}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
