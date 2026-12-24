"""Unit tests for tools/mine_kernel_fixes.py."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "mine_kernel_fixes.py"
spec = importlib.util.spec_from_file_location("mine_kernel_fixes", MODULE_PATH)
miner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(miner)

SCRIPT = Path(__file__).resolve().parents[1] / "mine_kernel_fixes.py"


def git_env(repo: Path, date: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = str(repo.parent / "empty-gitconfig")
    env["GIT_TERMINAL_PROMPT"] = "0"
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    return env


class TempKernelRepo:
    def __init__(self, root: Path) -> None:
        self.root = root / "kernel"
        self.root.mkdir()
        self.run_git("init", "-q", "-b", "main")
        self.run_git("config", "user.email", "tester@example.com")
        self.run_git("config", "user.name", "Tester")
        (self.root / "Makefile").write_text("VERSION = 6\nPATCHLEVEL = 0\n")
        (self.root / "include" / "linux").mkdir(parents=True)
        (self.root / "include" / "linux" / "placeholder.h").write_text("\n")
        self.run_git("add", "-A")
        self.run_git(
            "commit",
            "-q",
            "-m",
            "initial kernel tree",
            date="2023-12-31T00:00:00+00:00",
        )

    def run_git(
        self, *args: str, date: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.root), "-c", "commit.gpgsign=false", *args],
            capture_output=True,
            text=True,
            env=git_env(self.root, date),
            check=check,
        )

    def commit(self, message: str, files: dict[str, str], date: str) -> str:
        for rel, content in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        self.run_git("add", "-A")
        self.run_git("commit", "-q", "-m", message, date=date)
        return self.run_git("rev-parse", "HEAD").stdout.strip()


FIXTURE_LOG = (
    "\x1e"
    + "a" * 40
    + "\x1f2024-01-02T03:04:05+00:00\x1fDev\x1fbpf: fix bounds\x1f"
    + 'bpf: fix bounds\n\nFixes: '
    + "b" * 6
    + ' ("bpf: old bounds")\nReported-by: syzbot+abc@syzkaller.appspotmail.com\n'
    + "\x1f\n\nkernel/bpf/verifier.c\n"
    + "\x1e"
    + "c" * 40
    + "\x1f2024-01-03T03:04:05+00:00\x1fDev\x1fnet: unrelated\x1f"
    + "net: unrelated\n\nFixes: "
    + "d" * 6
    + ' ("net: old")\n'
    + "\x1f\n\nnet/core/dev.c\n"
    + "\x1e"
    + "e" * 40
    + "\x1f2024-01-04T03:04:05+00:00\x1fDev\x1fbpf: cleanup\x1f"
    + "bpf: cleanup\n\x1f\n\nkernel/bpf/verifier.c\n"
)


class ParseFixtureTests(unittest.TestCase):
    def test_filters_to_relevant_marked_commits(self) -> None:
        rows = miner.parse_git_log(FIXTURE_LOG)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["sha"], "a" * 40)
        self.assertEqual(row["subject"], "bpf: fix bounds")
        self.assertEqual(
            row["fixes"],
            [{"sha": "b" * 6, "subject": '("bpf: old bounds")'}],
        )
        self.assertEqual(row["cves"], [])
        self.assertEqual(row["syzbot"], ["syzbot+abc@syzkaller.appspotmail.com"])
        self.assertEqual(
            row["reported_by"], ["syzbot+abc@syzkaller.appspotmail.com"]
        )
        self.assertEqual(row["markers"], ["fixes", "reported-by", "syzbot"])
        self.assertEqual(row["files"], ["kernel/bpf/verifier.c"])

    def test_malformed_chunk_ignored(self) -> None:
        self.assertEqual(miner.parse_git_log("\x1eonly-two\x1ffields\x1f"), [])

    def test_cve_and_plain_cve_marker(self) -> None:
        row = miner.make_row(
            "f" * 40,
            "2024-01-05T00:00:00+00:00",
            "Dev",
            "bpf: cve",
            "bpf: cve\n\nCVE-2024-12345 and a CVE reference\n",
            ["kernel/bpf/verifier.c"],
        )
        assert row is not None
        self.assertEqual(row["cves"], ["CVE-2024-12345"])
        self.assertIn("cve", row["markers"])

    def test_syzbot_url_extraction(self) -> None:
        refs = miner.extract_syzbot(
            "verifier: fix crash\n\nLink: https://syzkaller.appspot.com/bug?extid=xyz\n"
        )
        self.assertEqual(refs, ["https://syzkaller.appspot.com/bug?extid=xyz"])

    def test_irrelevant_commit_rejected(self) -> None:
        self.assertIsNone(
            miner.make_row(
                "1" * 40,
                "2024-01-01T00:00:00+00:00",
                "Dev",
                "net: fix",
                "net: fix\n\nFixes: " + "2" * 6 + ' ("net: old")\n',
                ["net/core/dev.c"],
            )
        )


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = TempKernelRepo(self.tmp)
        self.sha1 = self.repo.commit(
            "bpf: fix verifier register tracking\n\n"
            'Fixes: abc123 ("bpf: old tracking")\n'
            "Reported-by: syzbot+abc@syzkaller.appspotmail.com\n",
            {"kernel/bpf/verifier.c": "1\n"},
            "2024-01-01T00:00:00+00:00",
        )
        self.repo.commit(
            "net: unrelated change\n\nFixes: abc123 (\"net: old\")\n",
            {"net/core/dev.c": "1\n"},
            "2024-01-02T00:00:00+00:00",
        )
        self.sha2 = self.repo.commit(
            "bpf: harden map lookup\n\nCVE-2024-12345: out of bounds\n",
            {"kernel/bpf/verifier.c": "2\n"},
            "2024-01-03T00:00:00+00:00",
        )
        self.repo.commit(
            "bpf: plain cleanup",
            {"kernel/bpf/verifier.c": "3\n"},
            "2024-01-04T00:00:00+00:00",
        )
        self.sha3 = self.repo.commit(
            "verifier: reject malformed program\n\n"
            "syzbot reported this.\n"
            "Link: https://syzkaller.appspot.com/bug?extid=abc123\n",
            {"kernel/bpf/verifier.c": "4\n"},
            "2024-01-05T00:00:00+00:00",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_script(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None,
            check=False,
        )

    def jsonl_rows(self, *args: str) -> list[dict[str, object]]:
        proc = self.run_script("--repo", str(self.repo.root), *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]

    def test_emits_deterministic_newest_first_jsonl(self) -> None:
        first = self.run_script("--repo", str(self.repo.root))
        second = self.run_script("--repo", str(self.repo.root))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, second.stdout)
        rows = [json.loads(line) for line in first.stdout.splitlines() if line.strip()]
        self.assertEqual([row["sha"] for row in rows], [self.sha3, self.sha2, self.sha1])
        self.assertEqual(rows[0]["markers"], ["syzbot"])
        self.assertEqual(rows[1]["cves"], ["CVE-2024-12345"])
        self.assertEqual(rows[2]["fixes"][0]["sha"], "abc123")
        self.assertEqual(rows[2]["files"], ["kernel/bpf/verifier.c"])

    def test_limit_and_since(self) -> None:
        rows = self.jsonl_rows("--limit", "1")
        self.assertEqual([row["sha"] for row in rows], [self.sha3])
        rows = self.jsonl_rows("--since", "2024-01-04T00:00:00+00:00")
        self.assertEqual([row["sha"] for row in rows], [self.sha3])

    def test_json_output_mode(self) -> None:
        proc = self.run_script("--repo", str(self.repo.root), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIsInstance(payload, list)
        self.assertEqual(len(payload), 3)

    def test_out_file(self) -> None:
        out = self.tmp / "nested" / "fixes.jsonl"
        proc = self.run_script(
            "--repo", str(self.repo.root), "--limit", "2", "--out", str(out)
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([row["sha"] for row in rows], [self.sha3, self.sha2])

    def test_defaults_to_cwd_when_kernel_repo(self) -> None:
        proc = self.run_script(cwd=self.repo.root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(proc.stdout.splitlines()), 3)

    def test_rejects_non_kernel_cwd(self) -> None:
        other = self.tmp / "other"
        other.mkdir()
        proc = self.run_script(cwd=other)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not a kernel tree", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_rejects_missing_or_non_git_repo(self) -> None:
        missing = self.tmp / "does-not-exist"
        proc = self.run_script("--repo", str(missing))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("does not exist", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

        plain = self.tmp / "plain"
        plain.mkdir()
        proc = self.run_script("--repo", str(plain))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_limit_must_be_positive(self) -> None:
        proc = self.run_script("--repo", str(self.repo.root), "--limit", "0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--limit", proc.stderr)


if __name__ == "__main__":
    unittest.main()
