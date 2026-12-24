#!/usr/bin/env python3
"""Validate a gap funnel summary and its optional kernel/precision columns.

The kernel-first gap funnel (``gap_campaign`` / ``gap_mine``) records the
funnel order plus kernel-column counters in ``summary.json``; evaluated
candidates are written to ``kernel.jsonl`` and kernel-REJECT programs that
look runtime-safe are written to ``precision-candidates.jsonl``.  This tool
gates those artifacts without needing a guest or privileged host kernel.

Contract checked (legacy summaries stay accepted where noted):

  * summary is a JSON object; counts are non-negative integers;
  * ``funnel`` is ``legacy`` or ``kernel-first`` (``kernel_first: true`` is
    also understood), and ``kernel`` (when present) is ``none|host|qemu``;
  * in kernel-first mode ``kernel_accept + kernel_reject + kernel_skipped``
    must equal ``programs``;
  * ``violations`` and ``kernel_accept_violations`` agree in kernel-first
    mode and ``kernel_accept_violations <= kernel_accept``;
  * ``mini_rejected_kernel_accept`` is accepted with that exact spelling
    and is optional for legacy summaries; the older misspelling
    ``min_rejected_kernel_accept`` is tolerated only as a missing field;
  * ``kernel_reject_runtime_safe <= kernel_reject``;
  * P2-2 (optional, validated when present): ``by_status`` counts use the
    finding-status names and agree with the classic counters;
    ``by_signature`` counts are non-negative; the ``kpi`` block has the
    P2-2 metric keys with ratios in [0, 1] (or null) and non-negative
    search time; ``verdict_cache_hits <= programs`` and
    ``search_budget_exhausted <= programs``;
  * with ``--verdict-cache PATH`` the persisted kernel-verdict cache is
    validated too: ACCEPT/REJECT rows only (never an infrastructure
    skip), non-empty key/kernel_tag/prog_type, unique keys;
  * kernel.jsonl rows have unique ids, ``verdict`` in ACCEPT/REJECT and
    never carry an infrastructure skip (timeout/not-privileged/... is not
    a verdict); when both files are given, row counts must agree with the
    summary counters that are present (legacy summaries may omit them);
  * precision-candidates.jsonl rows have unique ids and are kernel reject
    candidates; when ``kernel_reject_runtime_safe`` is present its count
    must match.

Exit status: 0 valid, 1 validation error, 2 I/O or CLI error.

Usage:

    python3 tools/validate_gap_funnel.py /tmp/out/summary.json \\
        --kernel-jsonl /tmp/out/kernel.jsonl \\
        --precision-candidates /tmp/out/precision-candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

VALID_FUNNELS = {"legacy", "kernel-first"}
VALID_KERNELS = {"none", "host", "qemu"}
VALID_VERDICTS = ("ACCEPT", "REJECT")

# P2-2 finding status model (src/fuzz/oracle.rs FindingStatus::name()).
VALID_STATUSES = {
    "kernel-invariant-fail",
    "kernel-accept+runtime-violation",
    "kernel-accept+claim-mismatch",
    "kernel-reject+runtime-safe",
    "model-only",
}

# P2-2 KPI block fields and whether they are ratios (0..1 or null).
KPI_RATIO_FIELDS = (
    "kernel_accept_yield",
    "runtime_violation_yield",
    "confirmation_ratio",
    "false_positive_rate",
)
KPI_TIME_FIELDS = ("input_search_secs", "input_search_ms_per_candidate")
KPI_REQUIRED_FIELDS = (
    "kernel_accept_yield",
    "runtime_violation_yield",
    "feature_coverage",
    "input_search_secs",
    "confirmation_ratio",
    "false_positive_rate",
)

# Infrastructure failure prefixes emitted by the guest agent / parsers.
# None of these is a kernel verdict, even if an agent encoded them as
# "REJECT <reason>".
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

CONTRACT_COUNTS = (
    "programs",
    "mini_accepted",
    "mini_rejected",
    "kernel_accept",
    "kernel_reject",
    "kernel_skipped",
    "mini_rejected_kernel_accept",
    "kernel_accept_violations",
    "violations",
    "kernel_reject_runtime_safe",
)

# Legacy-friendly optional counters that are still counts and must be
# non-negative when present.
OPTIONAL_COUNTS = (
    "min_rejected_kernel_accept",
    "no_gap_found",
    "unsupported",
    "inconclusive",
    "inputs_tried",
    "kernel_accept_no_gap",
    "kernel_accept_inconclusive",
    "kernel_accept_unsupported",
    "kernel_reject_runtime_violation",
    "kernel_reject_baseline_skipped",
    "decoded",
    "runtime_violations",
    "deduped",
    "qemu_batches",
    "qemu_batch_retries",
    "verdict_cache_hits",
    "verdict_cache_entries",
    "search_budget_exhausted",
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
    """Strict JSON parse; raises ValueError with a source-qualified message."""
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


def _is_count(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_ratio(value: Any) -> bool:
    return _is_number(value) and 0.0 <= float(value) <= 1.0


def validate_finding_status(summary: dict[str, Any]) -> list[str]:
    """Validate the P2-2 by_status / by_signature triage blocks.

    ``by_status`` uses the finding-status names from src/fuzz/oracle.rs and
    must agree with the classic funnel counters (the same events counted
    twice are a contract violation). ``by_signature`` maps a deterministic
    finding signature to its variant count.
    """
    errors: list[str] = []

    def count(name: str) -> int | None:
        value = summary.get(name)
        return value if _is_count(value) else None

    by_status = summary.get("by_status")
    if by_status is not None:
        if not isinstance(by_status, dict):
            errors.append(
                f"field 'by_status' must be a JSON object, got {type(by_status).__name__}"
            )
        else:

            def status(name: str) -> int | None:
                if name not in by_status:
                    return 0
                value = by_status[name]
                return value if _is_count(value) else None

            for key, value in by_status.items():
                if key not in VALID_STATUSES:
                    errors.append(
                        f"by_status key {key!r} is not a P2-2 finding status "
                        f"(expected one of: {', '.join(sorted(VALID_STATUSES))})"
                    )
                if not _is_count(value):
                    errors.append(
                        f"by_status[{key!r}] must be a non-negative integer, "
                        f"got {value!r}"
                    )
            pairs = (
                ("kernel-accept+runtime-violation", "kernel_accept_violations"),
                ("kernel-accept+claim-mismatch", "claim_mismatch"),
                ("kernel-reject+runtime-safe", "kernel_reject_runtime_safe"),
            )
            for status_name, counter in pairs:
                expected = count(counter)
                actual = status(status_name)
                if expected is not None and actual is not None and expected != actual:
                    errors.append(
                        f"status count mismatch: by_status[{status_name!r}]="
                        f"{actual} != {counter}={expected}"
                    )
            violations = count("violations")
            kernel_accept_violations = count("kernel_accept_violations")
            model_only = status("model-only")
            if (
                violations is not None
                and kernel_accept_violations is not None
                and model_only is not None
            ):
                expected = violations - kernel_accept_violations
                if expected < 0:
                    errors.append(
                        "count mismatch: violations="
                        f"{violations} < kernel_accept_violations="
                        f"{kernel_accept_violations}"
                    )
                elif model_only != expected:
                    errors.append(
                        "status count mismatch: by_status['model-only']="
                        f"{model_only} != violations-kernel_accept_violations="
                        f"{expected}"
                    )
            invariant = status("kernel-invariant-fail")
            kernel_reject = count("kernel_reject")
            if (
                invariant is not None
                and kernel_reject is not None
                and invariant > kernel_reject
            ):
                errors.append(
                    "status count mismatch: by_status['kernel-invariant-fail']="
                    f"{invariant} exceeds kernel_reject={kernel_reject}"
                )
            programs = count("programs")
            status_total = sum(
                value for value in by_status.values() if _is_count(value)
            )
            if programs is not None and status_total > programs:
                errors.append(
                    f"count mismatch: by_status total={status_total} exceeds "
                    f"programs={programs}"
                )

    by_signature = summary.get("by_signature")
    if by_signature is not None:
        if not isinstance(by_signature, dict):
            errors.append(
                "field 'by_signature' must be a JSON object, got "
                f"{type(by_signature).__name__}"
            )
        else:
            for key, value in by_signature.items():
                if not isinstance(key, str) or not key.strip():
                    errors.append(
                        f"by_signature key must be a non-empty string, got {key!r}"
                    )
                if not _is_count(value):
                    errors.append(
                        f"by_signature[{key!r}] must be a non-negative integer, "
                        f"got {value!r}"
                    )
    return errors


def validate_kpi(summary: dict[str, Any]) -> list[str]:
    """Validate the P2-2 ``kpi`` block (optional, additive)."""
    errors: list[str] = []
    kpi = summary.get("kpi")
    if kpi is None:
        return errors
    if not isinstance(kpi, dict):
        return [
            f"field 'kpi' must be a JSON object, got {type(kpi).__name__}"
        ]
    for field in KPI_REQUIRED_FIELDS:
        if field not in kpi:
            errors.append(f"kpi missing required field: {field}")
    for field in KPI_RATIO_FIELDS:
        value = kpi.get(field)
        if value is not None and not _is_ratio(value):
            errors.append(
                f"kpi.{field} must be a number in [0, 1] or null, got {value!r}"
            )
    for field in KPI_TIME_FIELDS:
        value = kpi.get(field)
        if value is None:
            continue
        if not _is_number(value) or float(value) < 0.0:
            errors.append(
                f"kpi.{field} must be a non-negative number or null, got {value!r}"
            )
    coverage = kpi.get("feature_coverage")
    if coverage is not None:
        if not isinstance(coverage, dict):
            errors.append(
                "kpi.feature_coverage must be a JSON object or null, got "
                f"{type(coverage).__name__}"
            )
        else:
            channels = coverage.get("input_channels")
            if channels is not None and (
                not isinstance(channels, list)
                or not all(isinstance(c, str) for c in channels)
            ):
                errors.append(
                    "kpi.feature_coverage.input_channels must be a list of "
                    f"strings, got {channels!r}"
                )
            helpers = coverage.get("helper_ids")
            if helpers is not None and (
                not isinstance(helpers, list)
                or not all(_is_int(h) for h in helpers)
            ):
                errors.append(
                    "kpi.feature_coverage.helper_ids must be a list of "
                    f"integers, got {helpers!r}"
                )
            classes = coverage.get("invariant_classes")
            if classes is not None and (
                not isinstance(classes, list)
                or not all(isinstance(c, str) for c in classes)
            ):
                errors.append(
                    "kpi.feature_coverage.invariant_classes must be a list of "
                    f"strings, got {classes!r}"
                )
    return errors


def validate_verdict_cache(
    rows: Iterable[Any],
    summary: dict[str, Any] | None = None,
    *,
    source: str = "<verdict-cache.jsonl>",
) -> list[str]:
    """Validate the P2-2 persisted kernel-verdict cache rows.

    The cache may only hold trustworthy kernel verdicts: ACCEPT or REJECT,
    never an infrastructure skip. A hit also requires the stored context
    (kernel tag, strict mode, prog_flags, prog type) to match, so those
    fields are part of the contract.
    """
    errors: list[str] = []
    seen: set[str] = set()
    row_list = list(rows)
    for index, row in enumerate(row_list, 1):
        prefix = f"{source}: row {index}"
        if not isinstance(row, dict):
            errors.append(
                f"{prefix}: row must be a JSON object, got {type(row).__name__}"
            )
            continue
        key = row.get("key")
        if not isinstance(key, str) or not key.strip():
            errors.append(f"{prefix}: field 'key' must be a non-empty string")
        else:
            prefix = f"{source}: key {key!r}"
            if key in seen:
                errors.append(f"{prefix}: duplicate key")
            seen.add(key)
        verdict = row.get("verdict")
        if verdict not in VALID_VERDICTS:
            errors.append(
                f"{prefix}: verdict must be ACCEPT or REJECT, got {verdict!r} "
                "(infrastructure skips are never cached)"
            )
        kernel_tag = row.get("kernel_tag")
        if not isinstance(kernel_tag, str) or not kernel_tag.strip():
            errors.append(
                f"{prefix}: field 'kernel_tag' must be a non-empty string"
            )
        if not isinstance(row.get("strict"), bool):
            errors.append(f"{prefix}: field 'strict' must be a boolean")
        prog_flags = row.get("prog_flags")
        if not _is_int(prog_flags) or prog_flags < 0:
            errors.append(
                f"{prefix}: field 'prog_flags' must be a non-negative integer"
            )
        prog_type = row.get("prog_type")
        if not isinstance(prog_type, str) or not prog_type.strip():
            errors.append(
                f"{prefix}: field 'prog_type' must be a non-empty string"
            )
        message = row.get("message")
        if message is not None:
            if not isinstance(message, str):
                errors.append(
                    f"{prefix}: field 'message' must be a string or null"
                )
            elif _infra_message(message):
                errors.append(
                    f"{prefix}: infrastructure failure {message!r} must not be "
                    "cached as a kernel verdict"
                )
        insn_idx = row.get("insn_idx")
        if insn_idx is not None and (not _is_int(insn_idx) or insn_idx < 0):
            errors.append(
                f"{prefix}: field 'insn_idx' must be a non-negative integer or null"
            )
    if summary is not None and isinstance(summary, dict):
        entries = summary.get("verdict_cache_entries")
        if _is_count(entries) and entries != len(row_list):
            errors.append(
                "verdict-cache count mismatch: "
                f"summary verdict_cache_entries={entries} but file has "
                f"{len(row_list)} rows"
            )
        hits = summary.get("verdict_cache_hits")
        programs = summary.get("programs")
        if _is_count(hits) and _is_count(programs) and hits > programs:
            errors.append(
                "count mismatch: verdict_cache_hits="
                f"{hits} exceeds programs={programs}"
            )
    return errors


def _normalize_funnel(summary: dict[str, Any], errors: list[str]) -> str | None:
    raw = summary.get("funnel")
    funnel: str | None = None
    if raw is not None:
        if not isinstance(raw, str):
            errors.append(
                f"field 'funnel' must be a string, got {type(raw).__name__}"
            )
        else:
            key = raw.strip().lower()
            if key in ("kernel-first", "kernel_first"):
                funnel = "kernel-first"
            elif key == "legacy":
                funnel = "legacy"
            else:
                errors.append(
                    f"invalid funnel {raw!r} (expected 'legacy' or 'kernel-first')"
                )

    flag = summary.get("kernel_first")
    kernel_first = False
    if flag is not None:
        if not isinstance(flag, bool):
            errors.append(
                f"field 'kernel_first' must be a boolean, got {type(flag).__name__}"
            )
        else:
            kernel_first = flag
            if funnel is not None and (funnel == "kernel-first") != kernel_first:
                errors.append(
                    "field 'kernel_first' disagrees with field 'funnel'"
                )
            if funnel is None and kernel_first:
                funnel = "kernel-first"
    if funnel is None and not kernel_first:
        # Legacy summaries predate the funnel field.
        return None
    return funnel


def validate_summary(summary: Any) -> list[str]:
    """Validate a parsed summary object; returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(summary, dict):
        return [
            f"summary must be a JSON object, got {type(summary).__name__}"
        ]

    funnel = _normalize_funnel(summary, errors)

    kernel = summary.get("kernel")
    if kernel is not None:
        if not isinstance(kernel, str) or kernel.strip().lower() not in VALID_KERNELS:
            errors.append(
                f"invalid kernel {kernel!r} (expected one of: none, host, qemu)"
            )

    for required in ("programs", "violations"):
        if required not in summary:
            errors.append(f"missing required field: {required}")

    for field in CONTRACT_COUNTS + OPTIONAL_COUNTS:
        if field not in summary:
            continue
        value = summary[field]
        if not _is_int(value):
            errors.append(
                f"field {field!r} must be a non-negative integer, got {value!r}"
            )
        elif value < 0:
            errors.append(
                f"field {field!r} must be non-negative, got {value}"
            )

    def count(name: str) -> int | None:
        value = summary.get(name)
        return value if _is_count(value) else None

    programs = count("programs")
    kernel_accept = count("kernel_accept")
    kernel_reject = count("kernel_reject")
    kernel_skipped = count("kernel_skipped")
    mini_accepted = count("mini_accepted")
    mini_rejected = count("mini_rejected")
    violations = count("violations")
    kernel_accept_violations = count("kernel_accept_violations")
    mini_rejected_kernel_accept = count("mini_rejected_kernel_accept")
    kernel_reject_runtime_safe = count("kernel_reject_runtime_safe")

    kernel_triple_present = all(
        name in summary
        for name in ("kernel_accept", "kernel_reject", "kernel_skipped")
    )

    if funnel == "kernel-first":
        for name in ("kernel_accept", "kernel_reject", "kernel_skipped"):
            if name not in summary:
                errors.append(
                    f"kernel-first summary missing required field: {name}"
                )
        if kernel_triple_present and all(
            count(name) is not None
            for name in ("kernel_accept", "kernel_reject", "kernel_skipped")
        ):
            total = (kernel_accept or 0) + (kernel_reject or 0) + (
                kernel_skipped or 0
            )
            if programs is not None and total != programs:
                errors.append(
                    "kernel-first count mismatch: kernel_accept+kernel_reject+"
                    f"kernel_skipped={total} != programs={programs}"
                )
        if kernel_accept_violations is not None and violations is not None:
            if kernel_accept_violations != violations:
                errors.append(
                    "kernel-first count mismatch: kernel_accept_violations="
                    f"{kernel_accept_violations} != violations={violations}"
                )
    elif kernel_triple_present and all(
        count(name) is not None
        for name in ("kernel_accept", "kernel_reject", "kernel_skipped")
    ):
        total = (kernel_accept or 0) + (kernel_reject or 0) + (
            kernel_skipped or 0
        )
        if programs is not None and total > programs:
            errors.append(
                "count mismatch: kernel_accept+kernel_reject+kernel_skipped="
                f"{total} exceeds programs={programs}"
            )

    if kernel_accept is not None and kernel_skipped is not None:
        if programs is not None and kernel_accept + kernel_skipped > programs:
            errors.append(
                "count mismatch: kernel_accept+kernel_skipped="
                f"{kernel_accept + kernel_skipped} exceeds programs={programs}"
            )

    if mini_accepted is not None and mini_rejected is not None and programs is not None:
        total = mini_accepted + mini_rejected
        if total > programs:
            errors.append(
                "count mismatch: mini_accepted+mini_rejected="
                f"{total} exceeds programs={programs}"
            )

    if kernel_accept_violations is not None:
        if kernel_accept is not None and kernel_accept_violations > kernel_accept:
            errors.append(
                "count mismatch: kernel_accept_violations="
                f"{kernel_accept_violations} exceeds kernel_accept={kernel_accept}"
            )
        if violations is not None and kernel_accept_violations > violations:
            errors.append(
                "count mismatch: kernel_accept_violations="
                f"{kernel_accept_violations} exceeds violations={violations}"
            )

    if mini_rejected_kernel_accept is not None:
        if kernel_accept is not None and mini_rejected_kernel_accept > kernel_accept:
            errors.append(
                "count mismatch: mini_rejected_kernel_accept="
                f"{mini_rejected_kernel_accept} exceeds kernel_accept={kernel_accept}"
            )
        if mini_rejected is not None and mini_rejected_kernel_accept > mini_rejected:
            errors.append(
                "count mismatch: mini_rejected_kernel_accept="
                f"{mini_rejected_kernel_accept} exceeds mini_rejected={mini_rejected}"
            )
        if programs is not None and mini_rejected_kernel_accept > programs:
            errors.append(
                "count mismatch: mini_rejected_kernel_accept="
                f"{mini_rejected_kernel_accept} exceeds programs={programs}"
            )

    if kernel_reject_runtime_safe is not None and kernel_reject is not None:
        if kernel_reject_runtime_safe > kernel_reject:
            errors.append(
                "count mismatch: kernel_reject_runtime_safe="
                f"{kernel_reject_runtime_safe} exceeds kernel_reject={kernel_reject}"
            )

    if kernel_skipped is not None and programs is not None:
        if kernel_skipped > programs:
            errors.append(
                f"count mismatch: kernel_skipped={kernel_skipped} exceeds programs={programs}"
            )

    # Legacy summaries may have recorded the misspelled field.  If the old
    # spelling is present next to the exact one they must not disagree.
    legacy_misspelled = count("min_rejected_kernel_accept")
    if (
        legacy_misspelled is not None
        and mini_rejected_kernel_accept is not None
        and legacy_misspelled != mini_rejected_kernel_accept
    ):
        errors.append(
            "conflicting fields: min_rejected_kernel_accept="
            f"{legacy_misspelled} != mini_rejected_kernel_accept="
            f"{mini_rejected_kernel_accept}"
        )

    # P2-2 additive counters stay within the program count.
    for name in ("verdict_cache_hits", "search_budget_exhausted"):
        value = count(name)
        if value is not None and programs is not None and value > programs:
            errors.append(
                f"count mismatch: {name}={value} exceeds programs={programs}"
            )

    errors.extend(validate_finding_status(summary))
    errors.extend(validate_kpi(summary))

    return errors


def parse_jsonl(text: str, source: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse JSONL into row objects, collecting per-line errors."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        prefix = f"{source}:{lineno}"
        try:
            obj = parse_json_text(raw, prefix)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(obj, dict):
            errors.append(
                f"{prefix}: row must be a JSON object, got {type(obj).__name__}"
            )
            continue
        rows.append(obj)
    return rows, errors


def _infra_message(message: Any) -> bool:
    if not isinstance(message, str):
        return False
    lowered = message.strip().lower()
    return any(lowered.startswith(prefix) for prefix in INFRA_PREFIXES)


def validate_kernel_rows(
    rows: Iterable[Any],
    summary: dict[str, Any] | None = None,
    *,
    source: str = "<kernel.jsonl>",
) -> list[str]:
    """Validate kernel-column rows and summary/column count consistency."""
    errors: list[str] = []
    seen: set[str] = set()
    counts = {"ACCEPT": 0, "REJECT": 0}
    row_list = list(rows)

    for index, row in enumerate(row_list, 1):
        prefix = f"{source}: row {index}"
        if not isinstance(row, dict):
            errors.append(
                f"{prefix}: row must be a JSON object, got {type(row).__name__}"
            )
            continue

        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"{prefix}: field 'id' must be a non-empty string")
        else:
            prefix = f"{source}: id {row_id!r}"
            if row_id in seen:
                errors.append(f"{prefix}: duplicate id")
            seen.add(row_id)

        if row.get("skip_reason") not in (None, ""):
            errors.append(
                f"{prefix}: infrastructure skips must not be written to "
                f"kernel.jsonl (skip_reason={row.get('skip_reason')!r})"
            )

        verdict = row.get("verdict")
        if not isinstance(verdict, str) or verdict not in VALID_VERDICTS:
            errors.append(
                f"{prefix}: verdict must be ACCEPT or REJECT, got {verdict!r} "
                "(infrastructure skips are not verdicts)"
            )
        else:
            counts[verdict] += 1

        message = row.get("message")
        if message is not None:
            if not isinstance(message, str):
                errors.append(f"{prefix}: field 'message' must be a string or null")
            elif _infra_message(message):
                errors.append(
                    f"{prefix}: infrastructure failure {message!r} must not be "
                    "recorded as a kernel verdict"
                )

        insn_idx = row.get("insn_idx")
        if insn_idx is not None and (
            not _is_int(insn_idx) or insn_idx < 0
        ):
            errors.append(
                f"{prefix}: field 'insn_idx' must be a non-negative integer or null"
            )

        errno = row.get("errno")
        if errno is not None and not _is_int(errno):
            errors.append(f"{prefix}: field 'errno' must be an integer or null")

        if "prog_type" in row and row["prog_type"] is not None:
            if not isinstance(row["prog_type"], str):
                errors.append(f"{prefix}: field 'prog_type' must be a string or null")
        if "caps" in row and row["caps"] is not None:
            if not isinstance(row["caps"], str):
                errors.append(f"{prefix}: field 'caps' must be a string or null")
        for flags_field in ("prog_flags", "flags"):
            if flags_field in row:
                value = row[flags_field]
                if not isinstance(value, (str, int, list)) or isinstance(value, bool):
                    errors.append(
                        f"{prefix}: field {flags_field!r} must be a string, "
                        "integer bitmask or list"
                    )

    if summary is not None and isinstance(summary, dict):
        if "kernel_accept" in summary:
            expected = summary.get("kernel_accept")
            if _is_count(expected) and expected != counts["ACCEPT"]:
                errors.append(
                    "kernel column count mismatch: "
                    f"summary kernel_accept={expected} but column has "
                    f"{counts['ACCEPT']} ACCEPT rows"
                )
        if "kernel_reject" in summary:
            expected = summary.get("kernel_reject")
            if _is_count(expected) and expected != counts["REJECT"]:
                errors.append(
                    "kernel column count mismatch: "
                    f"summary kernel_reject={expected} but column has "
                    f"{counts['REJECT']} REJECT rows"
                )

        programs = summary.get("programs")
        if _is_count(programs) and len(row_list) > programs:
            errors.append(
                f"kernel column has {len(row_list)} rows, more than "
                f"summary programs={programs}"
            )

        funnel = summary.get("funnel")
        kernel_first = (
            (isinstance(funnel, str) and funnel.strip().lower() in ("kernel-first", "kernel_first"))
            or summary.get("kernel_first") is True
        )
        if kernel_first:
            skipped = summary.get("kernel_skipped")
            if (
                _is_count(programs)
                and _is_count(skipped)
                and len(row_list) != programs - skipped
            ):
                errors.append(
                    "kernel column row count mismatch: "
                    f"column has {len(row_list)} rows but programs - "
                    f"kernel_skipped = {programs - skipped}"
                )

    return errors


def validate_precision_rows(
    rows: Iterable[Any],
    summary: dict[str, Any] | None = None,
    *,
    source: str = "<precision-candidates.jsonl>",
) -> list[str]:
    """Validate precision-candidate rows and optional summary count."""
    errors: list[str] = []
    seen: set[str] = set()
    row_list = list(rows)

    for index, row in enumerate(row_list, 1):
        prefix = f"{source}: row {index}"
        if not isinstance(row, dict):
            errors.append(
                f"{prefix}: row must be a JSON object, got {type(row).__name__}"
            )
            continue

        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"{prefix}: field 'id' must be a non-empty string")
        else:
            prefix = f"{source}: id {row_id!r}"
            if row_id in seen:
                errors.append(f"{prefix}: duplicate id")
            seen.add(row_id)

        if row.get("skip_reason") not in (None, ""):
            errors.append(
                f"{prefix}: infrastructure skips must not be written to "
                f"precision-candidates.jsonl (skip_reason={row.get('skip_reason')!r})"
            )

        if "verdict" in row and row["verdict"] is not None:
            if row["verdict"] != "REJECT":
                errors.append(
                    f"{prefix}: precision candidates must be kernel REJECT "
                    f"rows, got verdict {row['verdict']!r}"
                )

        for message_field in ("message", "kernel_message", "detail"):
            if message_field not in row or row[message_field] is None:
                continue
            value = row[message_field]
            if not isinstance(value, str):
                errors.append(
                    f"{prefix}: field {message_field!r} must be a string or null"
                )
            elif _infra_message(value):
                errors.append(
                    f"{prefix}: infrastructure failure {value!r} must not be a "
                    "precision candidate"
                )

        insn_idx = row.get("insn_idx")
        if insn_idx is not None and (not _is_int(insn_idx) or insn_idx < 0):
            errors.append(
                f"{prefix}: field 'insn_idx' must be a non-negative integer or null"
            )
        if "prog_type" in row and row["prog_type"] is not None:
            if not isinstance(row["prog_type"], str):
                errors.append(f"{prefix}: field 'prog_type' must be a string or null")

    if summary is not None and isinstance(summary, dict):
        if "kernel_reject_runtime_safe" in summary:
            expected = summary.get("kernel_reject_runtime_safe")
            if _is_count(expected) and expected != len(row_list):
                errors.append(
                    "precision-candidate count mismatch: "
                    f"summary kernel_reject_runtime_safe={expected} but file "
                    f"has {len(row_list)} rows"
                )
        if "kernel_reject" in summary:
            expected = summary.get("kernel_reject")
            if _is_count(expected) and len(row_list) > expected:
                errors.append(
                    f"precision-candidates file has {len(row_list)} rows, more "
                    f"than summary kernel_reject={expected}"
                )

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a gap funnel summary.json and optional kernel.jsonl / "
            "precision-candidates.jsonl artifacts."
        )
    )
    parser.add_argument(
        "summary",
        type=Path,
        help="funnel summary.json to validate",
    )
    parser.add_argument(
        "kernel_jsonl_pos",
        nargs="?",
        type=Path,
        help="optional kernel.jsonl (alternative to --kernel-jsonl)",
    )
    parser.add_argument(
        "--kernel-jsonl",
        dest="kernel_jsonl",
        type=Path,
        default=None,
        help="optional kernel column JSONL to cross-check",
    )
    parser.add_argument(
        "--precision-candidates",
        "--precision-jsonl",
        dest="precision_candidates",
        type=Path,
        default=None,
        help="optional precision-candidates.jsonl to cross-check",
    )
    parser.add_argument(
        "--verdict-cache",
        dest="verdict_cache",
        type=Path,
        default=None,
        help="optional persisted kernel-verdict cache (JSONL) to validate",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.kernel_jsonl_pos is not None and args.kernel_jsonl is not None:
        parser.error(
            "specify kernel.jsonl either positionally or with "
            "--kernel-jsonl, not both"
        )
    kernel_path = args.kernel_jsonl_pos or args.kernel_jsonl

    try:
        summary_text = args.summary.read_text()
    except OSError as exc:
        print(
            f"validate_gap_funnel: error: cannot read summary "
            f"{args.summary}: {exc}",
            file=sys.stderr,
        )
        return 2

    errors: list[str] = []
    summary: Any
    try:
        summary = parse_json_text(summary_text, str(args.summary))
    except ValueError as exc:
        print(f"validate_gap_funnel: error: {exc}", file=sys.stderr)
        return 1

    errors.extend(validate_summary(summary))
    summary_obj = summary if isinstance(summary, dict) else None

    if kernel_path is not None:
        try:
            kernel_text = kernel_path.read_text()
        except OSError as exc:
            print(
                f"validate_gap_funnel: error: cannot read kernel column "
                f"{kernel_path}: {exc}",
                file=sys.stderr,
            )
            return 2
        kernel_rows, parse_errors = parse_jsonl(kernel_text, str(kernel_path))
        errors.extend(parse_errors)
        errors.extend(
            validate_kernel_rows(
                kernel_rows, summary_obj, source=str(kernel_path)
            )
        )

    if args.verdict_cache is not None:
        try:
            cache_text = args.verdict_cache.read_text()
        except OSError as exc:
            print(
                f"validate_gap_funnel: error: cannot read verdict cache "
                f"{args.verdict_cache}: {exc}",
                file=sys.stderr,
            )
            return 2
        cache_rows, parse_errors = parse_jsonl(
            cache_text, str(args.verdict_cache)
        )
        errors.extend(parse_errors)
        errors.extend(
            validate_verdict_cache(
                cache_rows, summary_obj, source=str(args.verdict_cache)
            )
        )

    if args.precision_candidates is not None:
        try:
            precision_text = args.precision_candidates.read_text()
        except OSError as exc:
            print(
                f"validate_gap_funnel: error: cannot read precision "
                f"candidates {args.precision_candidates}: {exc}",
                file=sys.stderr,
            )
            return 2
        precision_rows, parse_errors = parse_jsonl(
            precision_text, str(args.precision_candidates)
        )
        errors.extend(parse_errors)
        errors.extend(
            validate_precision_rows(
                precision_rows,
                summary_obj,
                source=str(args.precision_candidates),
            )
        )

    if errors:
        for error in errors:
            print(f"validate_gap_funnel: error: {error}", file=sys.stderr)
        return 1

    print(
        "validate_gap_funnel: ok "
        f"summary={args.summary}"
        + (f" kernel_jsonl={kernel_path}" if kernel_path is not None else "")
        + (
            f" precision_candidates={args.precision_candidates}"
            if args.precision_candidates is not None
            else ""
        )
        + (
            f" verdict_cache={args.verdict_cache}"
            if args.verdict_cache is not None
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
