#!/usr/bin/env python3
"""Validate flag-matrix JSONL columns recorded through guest_replay.

Each row is one guest verdict for a program under a capability mode,
configuration flags and program type:

    {"id": "...", "verdict": "ACCEPT" | "REJECT",
     "prog_flags": "none" | "reg-invariants" | "rnd-hi32,state-freq" | ...,
     "caps": "priv" | "cap-bpf" | "cap-bpf-perfmon" | "unpriv",
     "prog_type": "SOCKET_FILTER" | null, ...}

``flags`` (integer bitmask or list) is accepted as an alias for
``prog_flags``; both are normalized to canonical flag names and must agree
when both are present.  Infrastructure failures (timeout, not-privileged,
cannot-read, invalid-program, no-error-line, invalid-flags,
unsupported-flag, ...) are not verdicts and make the matrix invalid.

Rows are grouped by ``(caps, flags, prog_type)`` and every non-baseline
row is compared against the same ``(caps, prog_type, id)`` row with
baseline flags ``none`` (or ``[]``/``0``).  Comparisons are classified as:

  * ``baseline`` - the flags=none row itself;
  * ``agree`` - same verdict (and same reject message/insn/errno);
  * ``flag-only-message-diff`` - both REJECT but diagnostic differs;
  * ``flag-only-invariant-candidate`` - baseline ACCEPT, flag REJECT with
    ``REG INVARIANTS VIOLATION`` / ``verifier bug:`` in the message;
  * ``flag-only-verdict-candidate`` - any other verdict flip;
  * ``unsupported-flag`` - flags!=none, baseline ACCEPT, flag REJECT with
    errno 22 (EINVAL from an unsupported prog_flags bit);
  * ``no-baseline`` - no baseline row for the same program/caps/type.

With ``--known-good-ids`` (comma-separated ids or a file) or
``--baseline-all-accept`` the gate fails (exit 1) when a known-good
ACCEPT program flips to REJECT under any non-baseline flag combination
(unsupported-flag rows are reported as capability skips, not flips) or
when a known-good baseline is not ACCEPT.

Exit status: 0 valid (and gate passed), 1 validation or gate failure,
2 I/O or CLI error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

VALID_VERDICTS = ("ACCEPT", "REJECT")
BASELINE_FLAGS: tuple[str, ...] = ()
BASELINE_SPEC = "none"

INFRA_PREFIXES = (
    "cannot-read",
    "invalid-program",
    "no-error-line",
    "not-privileged",
    "invalid-flags",
    "unsupported-flag",
    "agent-timeout",
    "timeout",
    "empty-output",
    "unparsed-output",
    "missing-output",
)

_FLAG_ORDER = ("rnd-hi32", "state-freq", "reg-invariants")
_FLAG_BITS = {"rnd-hi32": 4, "state-freq": 8, "reg-invariants": 128}
_FLAG_ALIASES = {
    "rnd-hi32": "rnd-hi32",
    "rnd_hi32": "rnd-hi32",
    "rndhi32": "rnd-hi32",
    "bpf_f_test_rnd_hi32": "rnd-hi32",
    "state-freq": "state-freq",
    "state_freq": "state-freq",
    "statefreq": "state-freq",
    "bpf_f_test_state_freq": "state-freq",
    "reg-invariants": "reg-invariants",
    "reg_invariants": "reg-invariants",
    "reginvariants": "reg-invariants",
    "bpf_f_test_reg_invariants": "reg-invariants",
    "none": "",
    "null": "",
    "0": "",
}

_CAP_ALIASES = {
    "priv": "priv",
    "privileged": "priv",
    "cap-bpf": "cap-bpf",
    "strict": "cap-bpf",
    "cap-bpf-perfmon": "cap-bpf-perfmon",
    "unpriv": "unpriv",
    "unprivileged": "unpriv",
}

_PROG_TYPE_NAMES = {
    1: "SOCKET_FILTER",
    2: "KPROBE",
    3: "SCHED_CLS",
    4: "SCHED_ACT",
    5: "TRACEPOINT",
    6: "XDP",
    7: "PERF_EVENT",
    8: "CGROUP_SKB",
    9: "CGROUP_SOCK",
    13: "SOCK_OPS",
    14: "SK_SKB",
    15: "CGROUP_DEVICE",
    17: "RAW_TRACEPOINT",
    18: "CGROUP_SOCK_ADDR",
    23: "CGROUP_SYSCTL",
    25: "CGROUP_SOCKOPT",
    26: "TRACING",
    28: "EXT",
    29: "LSM",
    30: "SK_LOOKUP",
    31: "SYSCALL",
}
_PROG_TYPE_ALIASES = {
    "SOCKETFILTER": "SOCKET_FILTER",
    "SCHEDCLS": "SCHED_CLS",
    "SCHEDACT": "SCHED_ACT",
    "PERFEVENT": "PERF_EVENT",
}

COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

CLASS_BASELINE = "baseline"
CLASS_AGREE = "agree"
CLASS_MESSAGE_DIFF = "flag-only-message-diff"
CLASS_INVARIANT = "flag-only-invariant-candidate"
CLASS_VERDICT_FLIP = "flag-only-verdict-candidate"
CLASS_UNSUPPORTED = "unsupported-flag"
CLASS_NO_BASELINE = "no-baseline"
FLIP_CLASSES = (CLASS_INVARIANT, CLASS_VERDICT_FLIP)


class MatrixRow:
    def __init__(
        self,
        *,
        id: str,
        verdict: str,
        message: str | None,
        insn_idx: int | None,
        errno: int | None,
        flags: tuple[str, ...],
        caps: str,
        prog_type: str,
        source: str,
        raw: dict[str, Any],
    ) -> None:
        self.id = id
        self.verdict = verdict
        self.message = message
        self.insn_idx = insn_idx
        self.errno = errno
        self.flags = flags
        self.caps = caps
        self.prog_type = prog_type
        self.source = source
        self.raw = raw
        self.classification: str | None = None

    @property
    def flags_spec(self) -> str:
        return BASELINE_SPEC if not self.flags else ",".join(self.flags)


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


def _order_flag_names(names: Iterable[str]) -> tuple[str, ...]:
    unique = set(names)
    ordered = [name for name in _FLAG_ORDER if name in unique]
    ordered.extend(sorted(unique.difference(_FLAG_ORDER)))
    return tuple(ordered)


def _flag_names_from_int(bits: int) -> tuple[str, ...]:
    if bits < 0:
        raise ValueError(f"flags bitmask must be non-negative, got {bits}")
    if bits == 0:
        return ()
    names: list[str] = []
    known_mask = 0
    for name, bit in _FLAG_BITS.items():
        known_mask |= bit
        if bits & bit:
            names.append(name)
    leftover = bits & ~known_mask
    if leftover:
        bit = 1
        while bit <= leftover:
            if leftover & bit:
                names.append(f"bit-{bit}")
            bit <<= 1
    return _order_flag_names(names)


def _normalize_flag_token(token: str) -> str:
    key = token.strip().lower()
    if not key:
        return ""
    if key in _FLAG_ALIASES:
        return _FLAG_ALIASES[key]
    alias = _FLAG_ALIASES.get(key.replace("-", "_"))
    if alias is not None:
        return alias
    canonical = key.replace("_", "-")
    if not _TOKEN_RE.fullmatch(canonical):
        raise ValueError(f"invalid flag token {token!r}")
    return canonical


def normalize_flags(value: Any) -> tuple[str, ...]:
    """Normalize a flags spec (name string, bitmask, list) to flag names."""
    if value is None:
        return ()
    if isinstance(value, bool):
        raise ValueError("flags must not be a boolean")
    if isinstance(value, int):
        return _flag_names_from_int(value)
    if isinstance(value, (list, tuple)):
        names: list[str] = []
        for item in value:
            names.extend(normalize_flags(item))
        return _order_flag_names(names)
    if not isinstance(value, str):
        raise ValueError(
            f"flags must be a string, integer bitmask or list, got "
            f"{type(value).__name__}"
        )
    text = value.strip()
    if not text or text.lower() in ("none", "null", "[]", "0"):
        return ()
    if text.startswith("["):
        try:
            parsed = json.loads(text, parse_constant=_reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid flags list {value!r}: {exc}") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"flags list must be a JSON array, got {value!r}")
        return normalize_flags(parsed)
    if re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", text):
        return _flag_names_from_int(int(text, 0))
    names = []
    for token in re.split(r"[,\s+|]+", text):
        if not token.strip():
            continue
        canonical = _normalize_flag_token(token)
        if canonical:
            names.append(canonical)
    return _order_flag_names(names)


def normalize_caps_value(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"caps must be a string, got {type(value).__name__}"
        )
    key = value.strip().lower()
    if not key or key in ("none", "null", "unspecified"):
        return None
    canonical = _CAP_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"unknown caps mode {value!r} (expected priv, cap-bpf, "
            "cap-bpf-perfmon or unpriv)"
        )
    return canonical


def normalize_prog_type(value: Any) -> str:
    if value is None:
        return "none"
    if not isinstance(value, str):
        raise ValueError(
            f"prog_type must be a string or null, got {type(value).__name__}"
        )
    text = value.strip()
    if not text or text.lower() in ("none", "null"):
        return "none"
    if text.lower().startswith("prog_type="):
        text = text.split("=", 1)[1].strip()
    if text.isdigit():
        return _PROG_TYPE_NAMES.get(int(text), text)
    name = text
    if name.upper().startswith("BPF_PROG_TYPE_"):
        name = name[len("BPF_PROG_TYPE_") :]
    name = name.upper().replace("-", "_")
    return _PROG_TYPE_ALIASES.get(name, name)


def _is_infra_message(message: str | None) -> bool:
    if not message:
        return False
    lowered = message.strip().lower()
    return any(lowered.startswith(prefix) for prefix in INFRA_PREFIXES)


def _is_invariant_message(message: str | None) -> bool:
    if not message:
        return False
    lowered = message.lower()
    return "reg invariants violation" in lowered or "verifier bug:" in lowered


def _has_control(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _parse_row(
    obj: dict[str, Any],
    loc: str,
    errors: list[str],
) -> MatrixRow | None:
    before = len(errors)
    row_id = obj.get("id")
    if not isinstance(row_id, str) or not row_id.strip():
        errors.append(f"{loc}: field 'id' must be a non-empty string")
        row_id = ""
    elif _has_control(row_id):
        errors.append(f"{loc}: field 'id' contains control characters")

    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict not in VALID_VERDICTS:
        errors.append(
            f"{loc}: verdict must be ACCEPT or REJECT, got {verdict!r} "
            "(infrastructure skips are not valid verdicts)"
        )
        verdict = ""

    if obj.get("skip_reason") not in (None, ""):
        errors.append(
            f"{loc}: infrastructure skip rows are not valid matrix verdicts "
            f"(skip_reason={obj.get('skip_reason')!r})"
        )

    message = obj.get("message")
    if message is not None:
        if not isinstance(message, str):
            errors.append(f"{loc}: field 'message' must be a string or null")
            message = None
        elif _is_infra_message(message):
            errors.append(
                f"{loc}: infrastructure failure message {message!r} is not a "
                "kernel verdict"
            )

    insn_idx = obj.get("insn_idx")
    if insn_idx is not None and (not _is_int(insn_idx) or insn_idx < 0):
        errors.append(
            f"{loc}: field 'insn_idx' must be a non-negative integer or null"
        )

    errno = obj.get("errno")
    if errno is not None and not _is_int(errno):
        errors.append(f"{loc}: field 'errno' must be an integer or null")

    flags: tuple[str, ...] = ()
    flag_values: list[tuple[str, tuple[str, ...]]] = []
    for field in ("prog_flags", "flags"):
        if field in obj and obj[field] is not None:
            try:
                flag_values.append((field, normalize_flags(obj[field])))
            except ValueError as exc:
                errors.append(f"{loc}: invalid {field!r}: {exc}")
    if flag_values:
        first_field, first = flag_values[0]
        flags = first
        for field, value in flag_values[1:]:
            if value != first:
                errors.append(
                    f"{loc}: conflicting flag fields: {first_field}="
                    f"{','.join(first) or 'none'} != {field}="
                    f"{','.join(value) or 'none'}"
                )

    caps_value = obj.get("caps")
    try:
        caps = normalize_caps_value(caps_value)
    except ValueError as exc:
        errors.append(f"{loc}: invalid 'caps': {exc}")
        caps = None

    use_unpriv = obj.get("use_unpriv")
    if use_unpriv is not None and not isinstance(use_unpriv, bool):
        errors.append(f"{loc}: field 'use_unpriv' must be a boolean or null")
        use_unpriv = None

    if use_unpriv is True:
        if caps is not None and caps != "unpriv":
            errors.append(
                f"{loc}: use_unpriv=true conflicts with caps={caps_value!r}"
            )
        caps = "unpriv"
    elif caps is None:
        caps = "priv"

    try:
        prog_type = normalize_prog_type(obj.get("prog_type"))
    except ValueError as exc:
        errors.append(f"{loc}: invalid 'prog_type': {exc}")
        prog_type = "none"

    # Optional provenance/basis fields: validate types when present so a
    # malformed provenance row cannot silently enter the gate.
    commit = obj.get("kernel_commit")
    if commit is not None:
        if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit.strip()):
            errors.append(
                f"{loc}: field 'kernel_commit' must be 7-40 hexadecimal "
                f"characters, got {commit!r}"
            )
    for field in (
        "kernel_version",
        "kernel_release",
        "basis",
        "source",
        "provenance",
    ):
        value = obj.get(field)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"{loc}: field {field!r} must be a non-empty string or null"
            )
        elif _has_control(value):
            errors.append(
                f"{loc}: field {field!r} contains control characters"
            )

    if "baseline_verdict" in obj and obj["baseline_verdict"] is not None:
        if obj["baseline_verdict"] not in VALID_VERDICTS:
            errors.append(
                f"{loc}: field 'baseline_verdict' must be ACCEPT or REJECT"
            )

    if len(errors) > before:
        return None
    return MatrixRow(
        id=row_id,
        verdict=verdict,
        message=message,
        insn_idx=insn_idx,
        errno=errno,
        flags=flags,
        caps=caps or "priv",
        prog_type=prog_type,
        source=loc,
        raw=obj,
    )


def _parse_entries(
    entries: Iterable[tuple[dict[str, Any], str]],
) -> tuple[list[MatrixRow], list[str]]:
    rows: list[MatrixRow] = []
    errors: list[str] = []
    seen: dict[tuple[str, str, str, tuple[str, ...]], str] = {}
    for obj, loc in entries:
        row = _parse_row(obj, loc, errors)
        if row is None:
            continue
        key = (row.caps, row.prog_type, row.id, row.flags)
        if key in seen:
            flags_spec = row.flags_spec
            errors.append(
                f"{loc}: duplicate matrix row for id={row.id!r} "
                f"caps={row.caps!r} prog_type={row.prog_type!r} "
                f"flags={flags_spec!r} (first at {seen[key]})"
            )
            continue
        seen[key] = loc
        rows.append(row)
    return rows, errors


def _classify_rows(rows: list[MatrixRow]) -> list[dict[str, Any]]:
    baselines = {
        (row.caps, row.prog_type, row.id): row
        for row in rows
        if row.flags == BASELINE_FLAGS
    }
    flips: list[dict[str, Any]] = []
    for row in rows:
        if row.flags == BASELINE_FLAGS:
            row.classification = CLASS_BASELINE
            continue
        baseline = baselines.get((row.caps, row.prog_type, row.id))
        if baseline is None:
            row.classification = CLASS_NO_BASELINE
            continue
        if row.verdict == baseline.verdict:
            if row.verdict == "REJECT" and (
                (row.message or ""),
                row.insn_idx,
                row.errno,
            ) != (
                (baseline.message or ""),
                baseline.insn_idx,
                baseline.errno,
            ):
                row.classification = CLASS_MESSAGE_DIFF
            else:
                row.classification = CLASS_AGREE
        elif (
            row.errno == 22
            and baseline.verdict == "ACCEPT"
            and row.verdict == "REJECT"
        ):
            row.classification = CLASS_UNSUPPORTED
        elif (
            baseline.verdict == "ACCEPT"
            and row.verdict == "REJECT"
            and _is_invariant_message(row.message)
        ):
            row.classification = CLASS_INVARIANT
        else:
            row.classification = CLASS_VERDICT_FLIP

        if row.classification in FLIP_CLASSES:
            flips.append(
                {
                    "id": row.id,
                    "caps": row.caps,
                    "prog_type": row.prog_type,
                    "flags": row.flags_spec,
                    "verdict": row.verdict,
                    "baseline_verdict": baseline.verdict,
                    "message": row.message,
                    "classification": row.classification,
                }
            )
    return flips


def _load_known_good(
    values: list[str] | None,
    files: list[str] | None,
) -> set[str]:
    known: set[str] = set()
    for spec in values or []:
        path = Path(spec)
        if path.is_file():
            text = path.read_text()
            known.update(_parse_id_file(text, str(path)))
        else:
            for part in spec.split(","):
                part = part.strip()
                if part:
                    known.add(part)
    for name in files or []:
        path = Path(name)
        text = path.read_text()
        known.update(_parse_id_file(text, str(path)))
    return known


def _parse_id_file(text: str, source: str) -> set[str]:
    ids: set[str] = set()
    stripped = text.strip()
    if not stripped:
        return ids
    if stripped.startswith("["):
        try:
            data = json.loads(stripped, parse_constant=_reject_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"{source}: invalid JSON id list: {exc}") from exc
        if not isinstance(data, list) or not all(
            isinstance(item, str) for item in data
        ):
            raise ValueError(f"{source}: id list must be a JSON array of strings")
        ids.update(item.strip() for item in data if item.strip())
        return ids
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line, parse_constant=_reject_constant)
            except (json.JSONDecodeError, ValueError):
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                ids.add(obj["id"].strip())
                continue
        for part in line.split(","):
            part = part.strip()
            if part:
                ids.add(part)
    return ids


def build_report(
    rows: list[MatrixRow],
    *,
    known_good: set[str] | None = None,
    baseline_all_accept: bool = False,
) -> dict[str, Any]:
    flips = _classify_rows(rows)
    known = set(known_good or ())
    if baseline_all_accept:
        known.update(
            row.id
            for row in rows
            if row.flags == BASELINE_FLAGS and row.verdict == "ACCEPT"
        )
    present_ids = {row.id for row in rows}
    known_good_flips: list[dict[str, Any]] = []
    known_good_baseline_failures: list[dict[str, Any]] = []
    for row in rows:
        if row.id not in known:
            continue
        if row.flags == BASELINE_FLAGS:
            if row.verdict != "ACCEPT":
                known_good_baseline_failures.append(
                    {
                        "id": row.id,
                        "caps": row.caps,
                        "prog_type": row.prog_type,
                        "verdict": row.verdict,
                        "message": row.message,
                    }
                )
            continue
        if row.classification == CLASS_UNSUPPORTED:
            continue
        if row.verdict == "REJECT":
            known_good_flips.append(
                {
                    "id": row.id,
                    "caps": row.caps,
                    "prog_type": row.prog_type,
                    "flags": row.flags_spec,
                    "verdict": row.verdict,
                    "message": row.message,
                    "classification": row.classification,
                }
            )

    groups_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row.caps, row.flags_spec, row.prog_type)
        group = groups_map.setdefault(
            key,
            {
                "caps": row.caps,
                "flags": row.flags_spec,
                "prog_type": row.prog_type,
                "rows": 0,
                "accept": 0,
                "reject": 0,
            },
        )
        group["rows"] += 1
        if row.verdict == "ACCEPT":
            group["accept"] += 1
        else:
            group["reject"] += 1

    class_counts: dict[str, int] = {}
    for row in rows:
        key = row.classification or "unknown"
        class_counts[key] = class_counts.get(key, 0) + 1

    uncomparable = [
        {
            "id": row.id,
            "caps": row.caps,
            "prog_type": row.prog_type,
            "flags": row.flags_spec,
            "verdict": row.verdict,
        }
        for row in rows
        if row.classification == CLASS_NO_BASELINE
    ]

    gate_failed = bool(known_good_flips or known_good_baseline_failures)
    return {
        "schema": "flag-matrix-validation-v1",
        "rows": len(rows),
        "groups": [groups_map[key] for key in sorted(groups_map)],
        "classifications": dict(sorted(class_counts.items())),
        "flips": flips,
        "uncomparable": uncomparable,
        "known_good": sorted(known),
        "known_good_flips": known_good_flips,
        "known_good_baseline_failures": known_good_baseline_failures,
        "known_good_missing": sorted(known - present_ids),
        "gate_failed": gate_failed,
    }


def parse_files(paths: list[Path]) -> tuple[list[MatrixRow], list[str]]:
    entries: list[tuple[dict[str, Any], str]] = []
    errors: list[str] = []
    for path in paths:
        text = path.read_text()
        for lineno, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            prefix = f"{path}:{lineno}"
            try:
                obj = parse_json_text(raw, prefix)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if not isinstance(obj, dict):
                errors.append(
                    f"{prefix}: row must be a JSON object, got "
                    f"{type(obj).__name__}"
                )
                continue
            entries.append((obj, prefix))
    rows, row_errors = _parse_entries(entries)
    errors.extend(row_errors)
    if not rows and not errors:
        errors.append("no matrix rows found")
    return rows, errors


def _expand_paths(raw_paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in raw_paths:
        if path.is_dir():
            found = sorted(
                child
                for child in path.iterdir()
                if child.is_file() and child.suffix == ".jsonl"
            )
            if not found:
                raise OSError(f"no .jsonl matrix files in directory {path}")
            expanded.extend(found)
        else:
            expanded.append(path)
    return expanded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate flag-matrix JSONL columns, classify flag-only flips "
            "against flags=none baselines, and gate known-good ACCEPT ids."
        )
    )
    parser.add_argument(
        "jsonl",
        nargs="+",
        type=Path,
        help="matrix JSONL file(s) or a directory containing *.jsonl",
    )
    parser.add_argument(
        "--known-good-ids",
        action="append",
        default=None,
        metavar="IDS_OR_FILE",
        help=(
            "known-good program ids (comma-separated or path to a file with "
            "one id per line / JSON list); may be repeated"
        ),
    )
    parser.add_argument(
        "--known-good-ids-file",
        action="append",
        default=None,
        metavar="PATH",
        help="file listing known-good program ids (one per line)",
    )
    parser.add_argument(
        "--baseline-all-accept",
        "--all-accept",
        dest="baseline_all_accept",
        action="store_true",
        help="treat every id with an ACCEPT baseline row as known-good",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        paths = _expand_paths(args.jsonl)
    except OSError as exc:
        print(f"validate_flag_matrix: error: {exc}", file=sys.stderr)
        return 2

    for path in paths:
        if not path.is_file():
            print(
                f"validate_flag_matrix: error: matrix file not found: {path}",
                file=sys.stderr,
            )
            return 2

    try:
        known_good = _load_known_good(
            args.known_good_ids, args.known_good_ids_file
        )
    except (OSError, ValueError) as exc:
        print(f"validate_flag_matrix: error: {exc}", file=sys.stderr)
        return 2

    try:
        rows, errors = parse_files(paths)
    except OSError as exc:
        print(f"validate_flag_matrix: error: {exc}", file=sys.stderr)
        return 2

    report = build_report(
        rows,
        known_good=known_good,
        baseline_all_accept=args.baseline_all_accept,
    )
    report["errors"] = errors
    report["valid"] = not errors
    print(json.dumps(report, sort_keys=True, indent=2))

    if errors:
        for error in errors:
            print(f"validate_flag_matrix: error: {error}", file=sys.stderr)
        return 1
    if report["gate_failed"]:
        for flip in report["known_good_flips"]:
            print(
                "validate_flag_matrix: error: known-good ACCEPT flip: "
                f"id={flip['id']} caps={flip['caps']} "
                f"prog_type={flip['prog_type']} flags={flip['flags']} "
                f"verdict={flip['verdict']} class={flip['classification']}",
                file=sys.stderr,
            )
        for failure in report["known_good_baseline_failures"]:
            print(
                "validate_flag_matrix: error: known-good baseline not ACCEPT: "
                f"id={failure['id']} caps={failure['caps']} "
                f"prog_type={failure['prog_type']} verdict={failure['verdict']}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
