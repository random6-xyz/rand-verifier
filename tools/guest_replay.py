#!/usr/bin/env python3
"""Submit a corpus manifest/batch to the qemu 9p share protocol (#168).

The qemu guest booted by ``tools/qemu-boot.sh`` mounts the 9p share at
``/mnt/host`` (the ``job/`` + ``out/`` layout from ``src/fuzz/qemu.rs``
and ``tools/qemu-share.sh``).  Its ``/init`` loop runs ``/mnt/host/run.sh``
when the host writes ``manifest``, ``run.sh`` and ``batch-ready``.  This
tool implements the host side of that protocol for the selftest corpus
(and other labelled manifests), so the kernel column is reproducible
without a privileged host kernel:

  1. read the JSONL manifest (the `tools/selftest_corpus.py` format),
  2. filter rows (``--skip-fixups``, ``--only-prog-type``),
  3. drop batches of up to 100 programs into ``share/job/`` together
     with their ``.maps`` / ``.progtype`` sidecars,
  4. write ``manifest``, a capability-aware ``run.sh`` and
     ``batch-ready`` and wait for the guest's ``out/<id>.out`` files,
  5. parse the agent's ``ACCEPT`` / ``REJECT <message> insn_idx=..``
     lines and write a JSONL kernel column consumable by
     ``replay --kernel-column`` (``id``, ``verdict``, ``message``).

Infrastructure failures reported by the agent (cannot-read, invalid
program, verifier timeout, not-privileged, missing/unparseable output)
are *not* kernel verdicts and are never written as fake rows; they are
counted and reported as skipped.

The guest writes its ``/proc/version``, kernel release and CPU count
into the share so each emitted row carries kernel provenance
(``kernel_version``, ``kernel_release``, ``kernel_commit`` when a commit is
present in the version string or supplied with ``--kernel-commit``). The
optional ``nr_cpu_ids`` field records the guest CPU count (#203): the kernel
bounds ``bpf_get_smp_processor_id`` (helper 8) to ``[0, nr_cpu_ids - 1]``, so
verdicts that depend on the CPU count are comparable.

Usage:

    python3 tools/guest_replay.py --share fuzz-out/qemu-assets/share \\
        --manifest /tmp/selftest-corpus/manifest.jsonl \\
        --programs /tmp/selftest-corpus/programs \\
        --out /tmp/kernel-column.jsonl

    python3 tools/guest_replay.py --share <share> \\
        --manifest <corpus>/manifest.jsonl --programs <corpus>/programs \\
        --out /tmp/unpriv.jsonl --skip-fixups --only-prog-type none \\
        --use-unpriv

Only the Python standard library is used; no privileged host operation
is performed.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

# Mirrors src/fuzz/qemu.rs::QEMU_BATCH.
QEMU_BATCH = 100
# Mirrors the host-side deadlines in src/fuzz/qemu.rs.
CONSUME_TIMEOUT = 60.0
RESULT_TIMEOUT = 300.0
RETRY_TIMEOUT = 120.0
POLL_INTERVAL = 0.05
SETTLE_DELAY = 0.1
BATCH_DONE_GRACE = 0.5

GUEST_VERSION_FILE = "guest-kernel-version"
GUEST_RELEASE_FILE = "guest-kernel-release"
# Guest CPU count (#203): the kernel bounds bpf_get_smp_processor_id
# (helper 8) to [0, nr_cpu_ids - 1], so verdicts that depend on it are
# only comparable when the CPU count is recorded with the column.
GUEST_NR_CPUS_FILE = "guest-nr-cpus"

CAP_MODES = ("priv", "cap-bpf", "cap-bpf-perfmon", "unpriv")
_CAP_ALIASES = {
    "priv": "priv",
    "privileged": "priv",
    "cap-bpf": "cap-bpf",
    "strict": "cap-bpf",
    "cap-bpf-perfmon": "cap-bpf-perfmon",
    "unpriv": "unpriv",
    "unprivileged": "unpriv",
}

# Canonical enum bpf_prog_type ABI numbers.  Kept here only to normalize
# --only-prog-type spellings and manifest rows without importing Rust.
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

# Infrastructure failure prefixes from src/fuzz/qemu.rs::parse_agent_verdict.
_INFRA_REJECT_PREFIXES = (
    "cannot-read",
    "invalid-program",
    "no-error-line",
    "not-privileged",
    "invalid-flags",
    "unsupported-flag",
)

# Flag specs accepted by /sbin/agent (`--flags`, AGENT_FLAGS, <file>.flags).
# The canonical spelling is the comma-separated hyphenated name list used in
# the sidecar and the matrix rows; ``none`` is the baseline (0-bit) spec.
FLAG_MODES = ("rnd-hi32", "state-freq", "reg-invariants")
FLAG_BITS = {"rnd-hi32": 4, "state-freq": 8, "reg-invariants": 128}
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
_FLAG_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _flag_names_from_int(bits: int) -> tuple[str, ...]:
    if bits < 0:
        raise ReplayError(f"flags bitmask must be non-negative (got {bits})")
    if bits == 0:
        return ()
    names: list[str] = []
    known = 0
    for name, bit in FLAG_BITS.items():
        known |= bit
        if bits & bit:
            names.append(name)
    leftover = bits & ~known
    if leftover:
        # Preserve unknown bits numerically so the agent fails closed
        # with invalid-flags instead of silently clearing the bit.
        return (str(bits),)
    return tuple(n for n in FLAG_MODES if n in names)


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
    if not _FLAG_TOKEN_RE.fullmatch(canonical):
        raise ReplayError(f"invalid flag token {token!r}")
    return canonical


def normalize_flags(value: Any) -> str:
    """Normalize a flags spec to the canonical comma-separated string."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        raise ReplayError("flags must not be a boolean")
    if isinstance(value, int):
        names = _flag_names_from_int(value)
        return "none" if not names else ",".join(names)
    if isinstance(value, (list, tuple)):
        names: set[str] = set()
        for item in value:
            spec = normalize_flags(item)
            if spec != "none":
                names.update(spec.split(","))
        if not names:
            return "none"
        ordered = [name for name in FLAG_MODES if name in names]
        ordered.extend(sorted(names.difference(FLAG_MODES)))
        return ",".join(ordered)
    if not isinstance(value, str):
        raise ReplayError(
            f"flags must be a string, integer bitmask or list (got "
            f"{type(value).__name__})"
        )
    text = value.strip()
    if not text or text.lower() in ("none", "null", "[]", "0"):
        return "none"
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"invalid flags list {value!r}: {exc}") from exc
        if not isinstance(parsed, list):
            raise ReplayError(f"flags list must be a JSON array (got {value!r})")
        return normalize_flags(parsed)
    if re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", text):
        return normalize_flags(int(text, 0))
    names: set[str] = set()
    for token in re.split(r"[,\s+|]+", text):
        if not token.strip():
            continue
        canonical = _normalize_flag_token(token)
        if canonical:
            names.add(canonical)
    if not names:
        return "none"
    ordered = [name for name in FLAG_MODES if name in names]
    ordered.extend(sorted(names.difference(FLAG_MODES)))
    return ",".join(ordered)

# Guest-side run script: the host writes this as run.sh and the init loop
# executes it once per batch.  It mirrors QEMU_RUN_SCRIPT in
# src/fuzz/qemu.rs, with two additions: the capability mode is forwarded
# to /sbin/agent (--caps), and the running kernel's /proc/version and
# release are recorded in the share for provenance (#168).
_RUN_SCRIPT_TEMPLATE = """#!/bin/sh
export AGENT_LOG_DIR=/mnt/host/out
cat /proc/version > "/mnt/host/{version_file}" 2>/dev/null
cat /proc/sys/kernel/osrelease > "/mnt/host/{release_file}" 2>/dev/null
grep -c ^processor /proc/cpuinfo > "/mnt/host/{nr_cpus_file}" 2>/dev/null
ls -la /mnt/host/job/ > /mnt/host/out/.diag-jobls 2>&1
ls /mnt/host/job/ >/dev/null 2>&1
id > /mnt/host/out/.diag-id 2>&1
ls -la /sbin/agent >> /mnt/host/out/.diag-id 2>&1
id /sbin/agent >> /mnt/host/out/.diag-id 2>&1 || true
chmod 777 /mnt/host/job /mnt/host/out 2>/dev/null
for f in /mnt/host/job/*.bin /mnt/host/job/*.maps /mnt/host/job/*.progtype /mnt/host/job/*.bin.flags; do
    if [ -e "$f" ]; then chmod 666 "$f" 2>/dev/null; fi
done
if [ -f /mnt/host/manifest ]; then
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        f="/mnt/host/job/$name.bin"
        [ -e "$f" ] || continue
        timeout 30 /sbin/agent --caps {caps}{agent_flags} "$f" > "/mnt/host/out/$name.out" 2>&1
        rc=$?
        if [ $rc -eq 124 ]; then
            echo "AGENT-TIMEOUT" > "/mnt/host/out/$name.out"
        fi
        rm -f "$f" "/mnt/host/job/$name.bin.maps" "/mnt/host/job/$name.bin.progtype" "/mnt/host/job/$name.bin.flags" 2>/dev/null
    done < /mnt/host/manifest
fi
touch /mnt/host/batch-done
"""


class ReplayError(Exception):
    """Fatal configuration/protocol error (not a kernel verdict)."""


@dataclasses.dataclass
class ManifestRow:
    id: str
    name: str | None = None
    file: str | None = None
    expected: str | None = None
    errstr: str | None = None
    result_unpriv: str | None = None
    prog_type: str | None = None
    prog_flags: str | None = None
    fixups: list[str] = dataclasses.field(default_factory=list)
    raw: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Job:
    row: ManifestRow
    name: str
    data: bytes
    maps: bytes | None = None
    prog_type: str | None = None
    flags: str = "none"


@dataclasses.dataclass
class ParsedOutput:
    verdict: str | None = None
    message: str | None = None
    insn_idx: int | None = None
    errno: int | None = None
    skip_reason: str | None = None


@dataclasses.dataclass
class KernelProvenance:
    commit: str | None = None
    version: str | None = None
    release: str | None = None
    # Optional guest CPU count (#203): the bpf_get_smp_processor_id
    # (helper 8) return range is [0, nr_cpu_ids - 1].
    nr_cpu_ids: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kernel_commit": self.commit,
            "kernel_version": self.version,
            "kernel_release": self.release,
            "nr_cpu_ids": self.nr_cpu_ids,
        }


# ── manifest parsing / filtering ────────────────────────────────────────────


def read_manifest(path: Path | str) -> list[ManifestRow]:
    """Parse a JSONL manifest, rejecting malformed or duplicate ids."""
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as exc:
        raise ReplayError(f"cannot read manifest {path}: {exc}") from exc

    rows: list[ManifestRow] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ReplayError(f"{path}:{lineno}: manifest row is not an object")
        row_id = obj.get("id")
        if not isinstance(row_id, str) or not row_id:
            raise ReplayError(f"{path}:{lineno}: manifest row needs a non-empty string id")
        if row_id in seen:
            raise ReplayError(f"{path}:{lineno}: duplicate manifest id {row_id!r}")
        seen.add(row_id)

        fixups_raw = obj.get("fixups") or []
        if isinstance(fixups_raw, str):
            fixups = [fixups_raw] if fixups_raw else []
        elif isinstance(fixups_raw, list):
            fixups = [str(item) for item in fixups_raw]
        else:
            raise ReplayError(f"{path}:{lineno}: fixups must be a list or string")

        rows.append(
            ManifestRow(
                id=row_id,
                name=_optional_str(obj.get("name")),
                file=_optional_str(obj.get("file")),
                expected=_optional_str(obj.get("expected")),
                errstr=_optional_str(obj.get("errstr")),
                result_unpriv=_optional_str(obj.get("result_unpriv")),
                prog_type=_optional_str(obj.get("prog_type")),
                prog_flags=_manifest_flags(obj, path, lineno),
                fixups=fixups,
                raw=obj,
            )
        )
    return rows


def _manifest_flags(obj: dict[str, Any], path: Path, lineno: int) -> str | None:
    value = obj.get("prog_flags")
    if value is None or value == "":
        value = obj.get("flags")
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ReplayError(f"{path}:{lineno}: flags must not be a boolean")
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    raise ReplayError(
        f"{path}:{lineno}: prog_flags/flags must be a string, bitmask or list"
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def normalize_caps(value: str) -> str:
    canonical = _CAP_ALIASES.get(value.strip().lower())
    if canonical is None:
        raise ReplayError(
            f"unknown capability mode {value!r} (expected one of: {', '.join(CAP_MODES)})"
        )
    return canonical


def normalize_prog_type(value: str | None) -> str | None:
    """Canonicalize a prog-type spelling; ``none``/absent maps to None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return None
    if text.lower().startswith("prog_type="):
        text = text.split("=", 1)[1].strip()
    if text.isdigit():
        return _PROG_TYPE_NAMES.get(int(text), text)
    name = text
    if name.upper().startswith("BPF_PROG_TYPE_"):
        name = name[len("BPF_PROG_TYPE_") :]
    name = name.upper().replace("-", "_")
    aliases = {
        "SOCKETFILTER": "SOCKET_FILTER",
        "SCHEDCLS": "SCHED_CLS",
        "SCHEDACT": "SCHED_ACT",
        "PERFEVENT": "PERF_EVENT",
    }
    return aliases.get(name, name)


def filter_rows(
    rows: Iterable[ManifestRow],
    *,
    skip_fixups: bool = False,
    only_prog_type: str | None = None,
) -> tuple[list[ManifestRow], dict[str, int]]:
    """Select rows for the guest; returns (selected, skip counts)."""
    wanted = normalize_prog_type(only_prog_type) if only_prog_type is not None else None
    selected: list[ManifestRow] = []
    skipped = {"fixups": 0, "prog_type": 0}
    for row in rows:
        if skip_fixups and row.fixups:
            skipped["fixups"] += 1
            continue
        if only_prog_type is not None:
            if normalize_prog_type(row.prog_type) != wanted:
                skipped["prog_type"] += 1
                continue
        selected.append(row)
    return selected, skipped


# ── job preparation / batching ───────────────────────────────────────────────


def _safe_job_name(row_id: str, used: set[str]) -> str:
    name = row_id[:-4] if row_id.endswith(".bin") else row_id
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name).strip(".")
    if not name:
        name = "job"
    base = name
    suffix = 2
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def _program_path(row: ManifestRow, programs_dir: Path) -> Path | None:
    candidates = [programs_dir / f"{row.id}.bin"]
    if row.id.endswith(".bin"):
        candidates.append(programs_dir / row.id)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _maps_source(row: ManifestRow, programs_dir: Path) -> bytes | None:
    base = row.id[:-4] if row.id.endswith(".bin") else row.id
    for candidate in (
        programs_dir / f"{base}.maps",
        programs_dir / f"{row.id}.maps",
    ):
        if candidate.is_file():
            return candidate.read_bytes()
    return None


def _prog_type_sidecar(row: ManifestRow, programs_dir: Path) -> str | None:
    if row.prog_type is not None and row.prog_type.strip().lower() not in ("none", ""):
        return row.prog_type.strip()
    base = row.id[:-4] if row.id.endswith(".bin") else row.id
    for candidate in (
        programs_dir / f"{base}.progtype",
        programs_dir / f"{row.id}.progtype",
    ):
        if candidate.is_file():
            value = candidate.read_text(errors="replace").strip()
            if value and value.lower() != "none":
                return value
    return None


def prepare_jobs(
    rows: Iterable[ManifestRow],
    programs_dir: Path | str,
    *,
    flags: str | None = None,
) -> tuple[list[Job], list[ManifestRow]]:
    """Load program bytes and sidecars; returns (jobs, missing rows).

    ``flags`` (from ``--flags``) overrides every row's manifest
    ``prog_flags``/``flags`` field; when it is None each job uses the
    manifest fallback (or ``none`` when absent).
    """
    programs_dir = Path(programs_dir)
    if not programs_dir.is_dir():
        raise ReplayError(f"programs directory not found: {programs_dir}")
    override_flags = normalize_flags(flags) if flags is not None else None
    jobs: list[Job] = []
    missing: list[ManifestRow] = []
    used: set[str] = set()
    for row in rows:
        program = _program_path(row, programs_dir)
        if program is None:
            missing.append(row)
            continue
        job_flags = (
            override_flags
            if override_flags is not None
            else normalize_flags(row.prog_flags)
        )
        jobs.append(
            Job(
                row=row,
                name=_safe_job_name(row.id, used),
                data=program.read_bytes(),
                maps=_maps_source(row, programs_dir),
                prog_type=_prog_type_sidecar(row, programs_dir),
                flags=job_flags,
            )
        )
    return jobs, missing


def chunk_jobs(jobs: list[Job], batch_size: int = QEMU_BATCH) -> list[list[Job]]:
    if batch_size <= 0:
        raise ReplayError("batch size must be positive")
    return [jobs[i : i + batch_size] for i in range(0, len(jobs), batch_size)]


# ── share protocol ───────────────────────────────────────────────────────────


def render_run_script(caps: str, flags: str | None = "none") -> str:
    canonical = normalize_caps(caps)
    agent_flags = ""
    if flags is not None:
        agent_flags = f" --flags {normalize_flags(flags)}"
    return _RUN_SCRIPT_TEMPLATE.format(
        caps=canonical,
        agent_flags=agent_flags,
        version_file=GUEST_VERSION_FILE,
        release_file=GUEST_RELEASE_FILE,
        nr_cpus_file=GUEST_NR_CPUS_FILE,
    )


def _try_chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def ensure_share(share: Path | str) -> Path:
    share = Path(share)
    if not share.is_dir():
        raise ReplayError(
            f"9p share directory not found: {share} "
            "(create it with tools/qemu-share.sh --fresh and boot the guest)"
        )
    job_dir = share / "job"
    out_dir = share / "out"
    job_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    # qemu-share.sh makes these world writable for the guest over 9p
    # (security_model=none); best-effort here for shares created by hand.
    _try_chmod(share, 0o777)
    _try_chmod(job_dir, 0o777)
    _try_chmod(out_dir, 0o777)
    return share


def clear_dir(directory: Path) -> None:
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            continue
        try:
            entry.unlink()
        except OSError:
            pass


def job_has_files(job_dir: Path) -> bool:
    try:
        return any(job_dir.iterdir())
    except OSError:
        return False


def _remove_marker(share: Path, name: str) -> None:
    try:
        (share / name).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def wait_guest_idle(share: Path, timeout: float = CONSUME_TIMEOUT) -> bool:
    """Wait until the guest consumed the previous batch."""
    job_dir = share / "job"
    marker = share / "batch-done"
    deadline = time.monotonic() + timeout
    while job_has_files(job_dir) or marker.exists():
        if time.monotonic() >= deadline:
            print(
                "guest_replay: warning: previous batch not consumed in time; "
                "clearing job dir",
                file=sys.stderr,
            )
            clear_dir(job_dir)
            _remove_marker(share, "batch-done")
            return False
        time.sleep(POLL_INTERVAL)
    return True


def wait_batch_done(share: Path, timeout: float = BATCH_DONE_GRACE) -> bool:
    """Give run.sh a moment to touch batch-done before removing markers.

    wait_for_results can observe the last job removed just before the
    guest executes its final ``touch batch-done``; waiting for that marker
    before the host deletes run.sh/batch-ready keeps a late touch from
    leaving a stale batch-done that would skip the next batch.
    """
    marker = share / "batch-done"
    deadline = time.monotonic() + timeout
    while not marker.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_INTERVAL)
    return True


def write_batch(
    share: Path | str,
    jobs: list[Job],
    caps: str = "priv",
    *,
    clear_out: bool = True,
    settle_delay: float = SETTLE_DELAY,
) -> None:
    """Write one job batch in the markerless 9p share protocol."""
    share = ensure_share(share)
    job_dir = share / "job"
    out_dir = share / "out"
    # stale markers would let the guest re-run the previous script
    for marker in ("batch-ready", "batch-done", "run.sh", "manifest"):
        _remove_marker(share, marker)
    if clear_out:
        clear_dir(out_dir)
    clear_dir(job_dir)

    names: list[str] = []
    for job in jobs:
        path = job_dir / f"{job.name}.bin"
        path.write_bytes(job.data)
        _try_chmod(path, 0o666)
        if job.maps is not None:
            maps_path = job_dir / f"{job.name}.bin.maps"
            maps_path.write_bytes(job.maps)
            _try_chmod(maps_path, 0o666)
        if job.prog_type:
            type_path = job_dir / f"{job.name}.bin.progtype"
            type_path.write_text(job.prog_type + "\n")
            _try_chmod(type_path, 0o666)
        flags_path = job_dir / f"{job.name}.bin.flags"
        flags_path.write_text(normalize_flags(job.flags) + "\n")
        _try_chmod(flags_path, 0o666)
        names.append(job.name)

    (share / "manifest").write_text("".join(f"{name}\n" for name in names))
    run_script = share / "run.sh"
    flag_specs = {normalize_flags(job.flags) for job in jobs}
    common_flags = next(iter(flag_specs)) if len(flag_specs) == 1 else None
    run_script.write_text(render_run_script(caps, common_flags))
    _try_chmod(run_script, 0o644)
    # give the 9p server a moment to settle freshly written metadata, as
    # the Rust host does before exposing batch-ready
    if settle_delay:
        time.sleep(settle_delay)
    (share / "batch-ready").write_text("1\n")


def wait_for_results(share: Path, names: list[str], timeout: float) -> bool:
    job_dir = share / "job"
    out_dir = share / "out"
    deadline = time.monotonic() + timeout
    while any(
        (job_dir / f"{name}.bin").exists()
        or not (out_dir / f"{name}.out").is_file()
        for name in names
    ):
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_INTERVAL)
    return True


# ── agent output parsing / provenance ────────────────────────────────────────


def parse_agent_output(text: str) -> ParsedOutput:
    """Parse one agent output file like src/fuzz/qemu.rs does.

    Infrastructure failures are returned with ``verdict=None`` and a
    ``skip_reason``: they are not kernel verdicts and must not become
    column rows.
    """
    first = next((line for line in text.splitlines() if line.strip()), None)
    if first is None:
        return ParsedOutput(skip_reason="empty-output")
    line = first.strip()
    if line == "ACCEPT":
        return ParsedOutput(verdict="ACCEPT")
    if line == "AGENT-TIMEOUT":
        return ParsedOutput(skip_reason="timeout")
    if not line.startswith("REJECT "):
        return ParsedOutput(skip_reason="unparsed-output")

    reason = line[len("REJECT ") :]
    for prefix in _INFRA_REJECT_PREFIXES:
        if reason.startswith(prefix):
            return ParsedOutput(skip_reason=prefix)

    errno: int | None = None
    match = re.search(r"\s+errno=(-?\d+)\s*$", reason)
    if match:
        errno = int(match.group(1))
        reason = reason[: match.start()]
    insn_idx: int | None = None
    match = re.search(r"\s+insn_idx=(\d+)\s*$", reason)
    if match:
        insn_idx = int(match.group(1))
        reason = reason[: match.start()]
    return ParsedOutput(
        verdict="REJECT",
        message=reason,
        insn_idx=insn_idx,
        errno=errno,
    )


def read_output_file(path: Path, attempts: int = 10) -> ParsedOutput:
    if not path.is_file():
        return ParsedOutput(skip_reason="missing-output")
    for _ in range(attempts):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            time.sleep(POLL_INTERVAL)
            continue
        if text.strip():
            return parse_agent_output(text)
        time.sleep(POLL_INTERVAL)
    return ParsedOutput(skip_reason="empty-output")


def _commit_from_path(share: Path) -> str | None:
    try:
        parts = share.resolve().parts
    except OSError:
        parts = share.parts
    for part in reversed(parts):
        match = re.search(
            r"(?:^|[-_])kernel[-_]([0-9a-fA-F]{7,40})(?=$|[-_])", part
        )
        if match:
            return match.group(1)
    return None


def _parse_nr_cpus(text: str) -> int | None:
    try:
        value = int(text.strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


def read_provenance(
    share: Path | str,
    *,
    kernel_commit: str | None = None,
    kernel_version: str | None = None,
    nr_cpus: int | None = None,
) -> KernelProvenance:
    """Collect the guest kernel provenance when available."""
    share = Path(share)

    version = (kernel_version or os.environ.get("KERNEL_VERSION") or "").strip() or None
    if version is None:
        for filename in (GUEST_VERSION_FILE, "kernel-version"):
            candidate = share / filename
            if candidate.is_file():
                content = candidate.read_text(errors="replace").strip()
                if content:
                    version = content
                    break

    release: str | None = None
    for filename in (GUEST_RELEASE_FILE, "kernel-release"):
        candidate = share / filename
        if candidate.is_file():
            content = candidate.read_text(errors="replace").strip()
            if content:
                release = content
                break
    if release is None and version:
        match = re.search(r"Linux version\s+(\S+)", version)
        if match:
            release = match.group(1)
        elif " " not in version:
            release = version

    commit = (kernel_commit or os.environ.get("KERNEL_COMMIT") or "").strip() or None
    if commit is None:
        candidate = share / "kernel-commit"
        if candidate.is_file():
            content = candidate.read_text(errors="replace").strip()
            if content:
                commit = content
    if commit is None:
        for text in (release, version):
            if not text:
                continue
            match = re.search(r"-g([0-9a-fA-F]{7,40})(?![0-9a-fA-F])", text)
            if match:
                commit = match.group(1)
                break
    if commit is None:
        commit = _commit_from_path(share)

    # Guest CPU count (#203): explicit --nr-cpus, then the guest's
    # recorded /proc/cpuinfo processor count, then RV_NR_CPU_IDS.
    cpu_count: int | None = nr_cpus if nr_cpus is not None and nr_cpus >= 1 else None
    if cpu_count is None:
        candidate = share / GUEST_NR_CPUS_FILE
        if candidate.is_file():
            cpu_count = _parse_nr_cpus(candidate.read_text(errors="replace"))
    if cpu_count is None:
        cpu_count = _parse_nr_cpus(os.environ.get("RV_NR_CPU_IDS", ""))

    return KernelProvenance(
        commit=commit, version=version, release=release, nr_cpu_ids=cpu_count
    )


def build_column_row(
    job: Job,
    parsed: ParsedOutput,
    *,
    caps: str,
    provenance: KernelProvenance,
    log_path: Path | str | None = None,
    log_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a `replay --kernel-column` compatible JSONL row."""
    if parsed.verdict is None:
        raise ValueError("cannot build a kernel column row without a verdict")
    prog_type = job.row.prog_type if job.row.prog_type is not None else job.prog_type
    row: dict[str, Any] = {
        "id": job.row.id,
        "verdict": parsed.verdict,
        "message": parsed.message,
        "insn_idx": parsed.insn_idx,
        "errno": parsed.errno,
        "prog_type": prog_type,
        "prog_flags": normalize_flags(job.flags),
        "caps": normalize_caps(caps),
        "use_unpriv": normalize_caps(caps) == "unpriv",
    }
    if log_path is not None:
        row["log_path"] = str(log_path)
    if log_sha256 is not None:
        row["log_sha256"] = log_sha256
    row.update(provenance.as_dict())
    return row


# ── batch execution ──────────────────────────────────────────────────────────


def run_batch(
    share: Path | str,
    jobs: list[Job],
    caps: str = "priv",
    *,
    result_timeout: float = RESULT_TIMEOUT,
    retry_timeout: float = RETRY_TIMEOUT,
    settle_delay: float = SETTLE_DELAY,
    batch_done_grace: float = BATCH_DONE_GRACE,
) -> list[tuple[Job, ParsedOutput]]:
    """Drive one batch through the guest and parse every result."""
    if not jobs:
        return []
    share = ensure_share(share)
    caps = normalize_caps(caps)
    wait_guest_idle(share)
    write_batch(share, jobs, caps, settle_delay=settle_delay)

    names = [job.name for job in jobs]
    complete = wait_for_results(share, names, result_timeout)
    if not complete:
        out_dir = share / "out"
        missing = [
            job for job in jobs if not (out_dir / f"{job.name}.out").is_file()
        ]
        if missing:
            print(
                f"guest_replay: warning: {len(missing)} job(s) not consumed; "
                "retrying once",
                file=sys.stderr,
            )
            clear_dir(share / "job")
            _remove_marker(share, "batch-done")
            write_batch(
                share, missing, caps, clear_out=False, settle_delay=settle_delay
            )
            wait_for_results(
                share, [job.name for job in missing], retry_timeout
            )

    wait_batch_done(share, batch_done_grace)
    clear_dir(share / "job")
    results: list[tuple[Job, ParsedOutput]] = []
    out_dir = share / "out"
    for job in jobs:
        results.append((job, read_output_file(out_dir / f"{job.name}.out")))

    # clean markers so the guest does not re-run the same batch and the
    # next batch's idle check passes immediately.  Remove batch-ready
    # first: the guest's init loop requires run.sh AND batch-ready AND
    # no batch-done, so this order never exposes a re-runnable window.
    for marker in ("batch-ready", "run.sh", "manifest", "batch-done"):
        _remove_marker(share, marker)
    return results


def collect_logs(
    share: Path | str, jobs: list[Job], log_dir: Path | str
) -> dict[str, Path]:
    """Copy full agent logs from ``share/out/<name>.log`` to ``log_dir``.

    The guest agent writes logs there when ``AGENT_LOG_DIR`` is set by
    ``run.sh``; missing logs are tolerated and simply not returned.  Logs
    must be collected before the next batch clears ``share/out``.
    """
    share = Path(share)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, Path] = {}
    for job in jobs:
        source = None
        for filename in (f"{job.name}.log", f"{job.name}.bin.log"):
            candidate = share / "out" / filename
            if candidate.is_file():
                source = candidate
                break
        if source is None:
            continue
        destination = log_dir / f"{job.name}.log"
        try:
            data = source.read_bytes()
            destination.write_bytes(data)
        except OSError:
            continue
        collected[job.name] = destination
    return collected


def execute_jobs(
    share: Path | str,
    jobs: list[Job],
    caps: str = "priv",
    *,
    batch_size: int = QEMU_BATCH,
    result_timeout: float = RESULT_TIMEOUT,
    retry_timeout: float = RETRY_TIMEOUT,
    settle_delay: float = SETTLE_DELAY,
    batch_done_grace: float = BATCH_DONE_GRACE,
    kernel_commit: str | None = None,
    kernel_version: str | None = None,
    nr_cpus: int | None = None,
    log_dir: Path | str | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Job, str]]]:
    """Run all jobs in batches and return (column rows, skipped jobs)."""
    share = Path(share)
    rows: list[dict[str, Any]] = []
    skipped: list[tuple[Job, str]] = []
    for batch in chunk_jobs(jobs, batch_size):
        results = run_batch(
            share,
            batch,
            caps,
            result_timeout=result_timeout,
            retry_timeout=retry_timeout,
            settle_delay=settle_delay,
            batch_done_grace=batch_done_grace,
        )
        collected = (
            collect_logs(share, batch, log_dir) if log_dir is not None else {}
        )
        provenance = read_provenance(
            share,
            kernel_commit=kernel_commit,
            kernel_version=kernel_version,
            nr_cpus=nr_cpus,
        )
        for job, parsed in results:
            if parsed.verdict is None:
                skipped.append((job, parsed.skip_reason or "no-verdict"))
                continue
            log_path = collected.get(job.name)
            log_sha256 = None
            if log_path is not None:
                try:
                    log_sha256 = hashlib.sha256(log_path.read_bytes()).hexdigest()
                except OSError:
                    log_path = None
            rows.append(
                build_column_row(
                    job,
                    parsed,
                    caps=caps,
                    provenance=provenance,
                    log_path=log_path,
                    log_sha256=log_sha256,
                )
            )
    return rows, skipped


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay a corpus manifest through the qemu 9p share guest and "
            "write a replay --kernel-column JSONL file."
        )
    )
    parser.add_argument(
        "--share",
        required=True,
        type=Path,
        help="qemu 9p share directory (contains job/ and out/)",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="JSONL corpus manifest (selftest_corpus.py format)",
    )
    parser.add_argument(
        "--programs",
        required=True,
        type=Path,
        help="directory with <id>.bin programs and optional sidecars",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output JSONL kernel column for replay --kernel-column",
    )
    parser.add_argument(
        "--skip-fixups",
        action="store_true",
        help="skip manifest rows that need selftest loader fixups",
    )
    parser.add_argument(
        "--only-prog-type",
        metavar="TYPE",
        help="only rows with this prog_type (use 'none' for rows without one)",
    )
    parser.add_argument(
        "--use-unpriv",
        action="store_true",
        help="run the guest agent with --caps unpriv",
    )
    parser.add_argument(
        "--caps",
        metavar="MODE",
        help="guest agent capability mode: priv, cap-bpf, cap-bpf-perfmon, unpriv",
    )
    parser.add_argument(
        "--flags",
        default=None,
        metavar="SPEC",
        help=(
            "prog_flags spec for the guest agent (default none: use each "
            "manifest row's prog_flags/flags fallback); accepts names like "
            "reg-invariants,state-freq or a bitmask"
        ),
    )
    parser.add_argument(
        "--keep-logs",
        action="store_true",
        help=(
            "copy full guest agent logs from out/<name>.log beside the "
            "JSONL rows (optional log_path/log_sha256 fields)"
        ),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help=(
            "destination directory for --keep-logs (default: directory of "
            "--out); implies --keep-logs"
        ),
    )
    parser.add_argument(
        "--kernel-commit",
        default=None,
        help="kernel commit to record in provenance (overrides auto-detection)",
    )
    parser.add_argument(
        "--kernel-version",
        default=None,
        help="kernel version string to record (overrides the guest's /proc/version)",
    )
    parser.add_argument(
        "--nr-cpus",
        type=int,
        default=None,
        help=(
            "guest CPU count to record as nr_cpu_ids (#203; overrides the "
            "guest's guest-nr-cpus file and RV_NR_CPU_IDS)"
        ),
    )
    return parser.parse_args(argv)


def resolve_caps(args: argparse.Namespace) -> str:
    explicit = normalize_caps(args.caps) if args.caps else None
    if args.use_unpriv:
        if explicit is not None and explicit != "unpriv":
            raise ReplayError(
                f"--use-unpriv conflicts with --caps {args.caps}"
            )
        return "unpriv"
    return explicit or "priv"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        caps = resolve_caps(args)
        flags = normalize_flags(args.flags) if args.flags is not None else None
        keep_logs = bool(args.keep_logs or args.log_dir is not None)
        log_dir = args.log_dir
        if keep_logs and log_dir is None:
            log_dir = args.out.parent
        rows = read_manifest(args.manifest)
        selected, filtered = filter_rows(
            rows,
            skip_fixups=args.skip_fixups,
            only_prog_type=args.only_prog_type,
        )
        jobs, missing = prepare_jobs(selected, args.programs, flags=flags)
        if not jobs:
            raise ReplayError(
                "no jobs selected "
                f"(manifest rows: {len(rows)}, after filters: {len(selected)})"
            )
        ensure_share(args.share)
        if not (args.share / "guest-ready").exists():
            print(
                "guest_replay: warning: guest-ready marker missing; "
                "is the guest booted? (tools/qemu-boot.sh)",
                file=sys.stderr,
            )

        if args.nr_cpus is not None and args.nr_cpus < 1:
            raise ReplayError(f"--nr-cpus must be >= 1 (got {args.nr_cpus})")
        column_rows, skipped = execute_jobs(
            args.share,
            jobs,
            caps,
            kernel_commit=args.kernel_commit,
            kernel_version=args.kernel_version,
            nr_cpus=args.nr_cpus,
            log_dir=log_dir,
        )

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as handle:
            for row in column_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

        provenance = read_provenance(
            args.share,
            kernel_commit=args.kernel_commit,
            kernel_version=args.kernel_version,
            nr_cpus=args.nr_cpus,
        )
        print(
            f"guest_replay: selected {len(selected)}/{len(rows)} rows "
            f"(skipped fixups={filtered['fixups']}, "
            f"prog_type={filtered['prog_type']}, "
            f"missing programs={len(missing)}); "
            f"wrote {len(column_rows)} verdicts, skipped {len(skipped)} "
            f"infrastructure failures -> {args.out}"
        )
        if (
            provenance.version
            or provenance.release
            or provenance.commit
            or provenance.nr_cpu_ids is not None
        ):
            print(
                "guest_replay: kernel provenance: "
                f"commit={provenance.commit} release={provenance.release} "
                f"version={provenance.version} nr_cpu_ids={provenance.nr_cpu_ids}",
                file=sys.stderr,
            )
        if skipped:
            by_reason: dict[str, int] = {}
            for _, reason in skipped:
                by_reason[reason] = by_reason.get(reason, 0) + 1
            detail = ", ".join(
                f"{reason}={count}"
                for reason, count in sorted(by_reason.items())
            )
            print(
                f"guest_replay: skipped non-verdict results: {detail}",
                file=sys.stderr,
            )
        return 0 if column_rows else 1
    except ReplayError as exc:
        print(f"guest_replay: error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"guest_replay: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
