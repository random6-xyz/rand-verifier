"""Tests for the gap-campaign driver script (selftest job selection and flags)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
SCRIPT = TOOLS / "gap-campaign.sh"

STUB_GAP_FIND = """#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_LOG"
exit 0
"""

STUB_GAP_CAMPAIGN = """#!/usr/bin/env bash
exit 0
"""


def write_stub(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class GapCampaignSelftestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        write_stub(self.bin_dir / "gap_find", STUB_GAP_FIND)
        write_stub(self.bin_dir / "gap_campaign", STUB_GAP_CAMPAIGN)
        self.log = root / "invocations.log"
        self.log.write_text("")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["GAP_BIN_DIR"] = str(self.bin_dir)
        env["STUB_LOG"] = str(self.log)
        return env

    def make_corpus(self) -> Path:
        corpus = Path(self.tmp.name) / "corpus"
        programs = corpus / "programs"
        programs.mkdir(parents=True)
        rows = [
            {"id": "plain_accept", "expected": "ACCEPT", "prog_type": "socket_filter", "fixups": []},
            {"id": "fixup_accept", "expected": "ACCEPT", "prog_type": "socket_filter", "fixups": ["map_fd"]},
            {"id": "fixup_verbose", "expected": "VERBOSE_ACCEPT", "prog_type": "", "fixups": ["kfunc_call"]},
            {"id": "no_fixup_key", "expected": "VERBOSE_ACCEPT", "prog_type": "xdp"},
            {"id": "reject_row", "expected": "REJECT", "prog_type": "socket_filter", "fixups": []},
        ]
        (corpus / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        for row in rows:
            (programs / f"{row['id']}.bin").write_bytes(b"\x00" * 8)
        return corpus

    def invocations(self) -> list[str]:
        return [line for line in self.log.read_text().splitlines() if line.strip()]

    def test_selftest_passes_assume_accept_and_skips_fixups(self) -> None:
        corpus = self.make_corpus()
        out = Path(self.tmp.name) / "out"
        proc = subprocess.run(
            [str(SCRIPT), "--selftest", str(corpus), "--out", str(out)],
            capture_output=True, text=True, env=self.env(), check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.invocations()
        self.assertEqual(len(calls), 2, calls)
        names = [Path(call.split()[0]).stem for call in calls]
        self.assertEqual(names, ["plain_accept", "no_fixup_key"])
        for call in calls:
            self.assertIn("--assume-accept", call)
            self.assertNotIn("--kernel", call)
        by_name = {Path(call.split()[0]).stem: call for call in calls}
        self.assertIn("--prog-type socket_filter", by_name["plain_accept"])
        self.assertNotIn("--prog-type", by_name["no_fixup_key"])

    def test_corpus_mode_does_not_pass_assume_accept(self) -> None:
        corpus = Path(self.tmp.name) / "flat"
        corpus.mkdir()
        (corpus / "one.bin").write_bytes(b"\x00" * 8)
        out = Path(self.tmp.name) / "out-corpus"
        proc = subprocess.run(
            [str(SCRIPT), "--corpus", str(corpus), "--out", str(out)],
            capture_output=True, text=True, env=self.env(), check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.invocations()
        self.assertEqual(len(calls), 1, calls)
        self.assertNotIn("--assume-accept", calls[0])


if __name__ == "__main__":
    unittest.main()
