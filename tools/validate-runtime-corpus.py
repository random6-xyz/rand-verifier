#!/usr/bin/env python3
"""Validate the sanitizing runtime axis against the kernel-ACCEPT selftest corpus.

For every program the kernel verifier is expected to ACCEPT (privileged), run
`gap_find --assume-accept --privileged` with the search phase disabled. Any
runtime violation flagged there is a false positive of the runtime model
(the program is kernel-accepted, so it cannot be a verifier<->execution gap
unless a confirmation tier proves otherwise).

usage: tools/validate-runtime-corpus.py [--corpus DIR] [--bin PATH]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/tmp/selftest-corpus")
    ap.add_argument("--bin", default=str(ROOT / "target/debug/gap_find"))
    ap.add_argument("--max-enum", type=int, default=64)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    corpus = Path(args.corpus)
    manifest = corpus / "manifest.jsonl"
    programs = corpus / "programs"
    if not manifest.exists():
        print(f"error: missing manifest {manifest}", file=sys.stderr)
        return 2

    total = clean = unsupported = inconclusive = errors = flagged = decode_gaps = 0
    findings = []
    error_list = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        expected = entry.get("expected")
        if expected not in ("ACCEPT", "VERBOSE_ACCEPT"):
            continue
        prog = programs / f"{entry['id']}.bin"
        if not prog.exists():
            continue
        total += 1
        cmd = [
            args.bin,
            str(prog),
            "--assume-accept",
            "--privileged",
            "--no-fuzz",
            "--max-enum",
            str(args.max_enum),
            "--json",
        ]
        if entry.get("prog_type"):
            cmd += ["--prog-type", entry["prog_type"]]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 1:
            flagged += 1
            try:
                rep = json.loads(proc.stdout)
                verdict = rep.get("verdict")
                violation = rep.get("violation")
                findings.append((entry["id"], verdict, violation))
            except Exception:
                findings.append((entry["id"], "?", proc.stdout[:200]))
        elif proc.returncode == 2:
            msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""
            if "decode error" in msg:
                decode_gaps += 1
            else:
                errors += 1
                error_list.append((entry["id"], msg))
        elif proc.returncode == 0:
            try:
                rep = json.loads(proc.stdout)
                verdict = rep.get("verdict")
            except Exception:
                verdict = "?"
            if verdict == "unsupported":
                unsupported += 1
            elif verdict == "inconclusive":
                inconclusive += 1
            else:
                clean += 1
        else:
            errors += 1
            error_list.append((entry["id"], f"exit {proc.returncode}"))

    print(
        f"corpus: total={total} clean={clean} unsupported={unsupported} "
        f"inconclusive={inconclusive} flagged={flagged} decode_gaps={decode_gaps} errors={errors}"
    )
    show = args.show or len(findings)
    for fid, verdict, violation in findings[:show]:
        print(f"  FINDING {fid}: {verdict} :: {violation}")
    for fid, msg in error_list[:show]:
        print(f"  ERROR {fid}: {msg}")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
