"""Unit tests for tools/check-kernel-baseline.sh (#167)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check-kernel-baseline.sh"
COMMIT = "1111111111111111111111111111111111111111"
VERSION = "9.9.9-rc1"


class CheckKernelBaselineTests(unittest.TestCase):
    def make_repo(self, tmp: str) -> Path:
        root = Path(tmp)
        (root / "tools").mkdir()
        (root / ".github" / "workflows").mkdir(parents=True)
        (root / "tools" / "check-kernel-baseline.sh").write_text(
            SCRIPT.read_text()
        )
        (root / "tools" / "kernel-baseline.env").write_text(
            f"KERNEL_COMMIT={COMMIT}\n"
            f"KERNEL_VERSION={VERSION}\n"
            "KERNEL_LABEL=bpf-next-9.9.9-rc1\n"
        )
        (root / "tools" / "selftest-corpus.lock").write_text(
            '{"kernel_commit": "%s", "fragments": 1, "programs": 1, '
            '"skipped": 0, "catalog_sha256": "abc"}\n' % COMMIT
        )
        (root / ".github" / "workflows" / "ci.yml").write_text(
            "steps:\n"
            "  - run: git fetch -q --depth 1 origin %s\n" % COMMIT
        )
        (root / "tools" / "SELFTEST_REPLAY.md").write_text(
            f"## Current baseline (bpf-next `{VERSION}`, `{COMMIT[:12]}`)\n"
        )
        return root

    def run_checker(self, root: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(root / "tools" / "check-kernel-baseline.sh")],
            cwd=root,
            capture_output=True,
            text=True,
        )

    def test_clean_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_checker(self.make_repo(tmp))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("kernel baseline ok", result.stdout)

    def test_lock_commit_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_repo(tmp)
            (root / "tools" / "selftest-corpus.lock").write_text(
                '{"kernel_commit": "%s"}\n' % ("2" * 40)
            )
            result = self.run_checker(root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("corpus lock kernel_commit mismatch", result.stderr)

    def test_ci_fetch_commit_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_repo(tmp)
            (root / ".github" / "workflows" / "ci.yml").write_text(
                "steps:\n  - run: git fetch -q --depth 1 origin %s\n"
                % ("3" * 40)
            )
            result = self.run_checker(root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CI fetch commit mismatch", result.stderr)

    def test_stale_doc_ref_needs_historical_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_repo(tmp)
            (root / "tools" / "OLD.md").write_text(
                "Measured on bpf-next `deadbeef1234` at version `7.2.0-rc6`.\n"
            )
            result = self.run_checker(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("stale kernel SHA", result.stderr)
            self.assertIn("stale kernel version", result.stderr)

            (root / "tools" / "OLD.md").write_text(
                "Historical measurement on bpf-next `deadbeef1234` at version "
                "`7.2.0-rc6`.\n"
            )
            result = self.run_checker(root)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_current_baseline_doc_must_record_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self.make_repo(tmp)
            (root / "tools" / "SELFTEST_REPLAY.md").write_text(
                "## Current baseline\n"
            )
            result = self.run_checker(root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not record current version", result.stderr)
        self.assertIn("does not record current commit", result.stderr)


if __name__ == "__main__":
    unittest.main()
