"""Unit tests for tools/validate-runtime-corpus.py (P2-2 false-positive KPI).

The tool shells out to a gap_find binary; the tests substitute a stub
binary so no build, privileges or kernel column are needed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import stat
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "validate-runtime-corpus.py"
spec = importlib.util.spec_from_file_location("validate_runtime_corpus", MODULE_PATH)
validate_runtime_corpus = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(validate_runtime_corpus)


STUB_BIN = """#!/usr/bin/env python3
import json, sys
prog = sys.argv[1]
name = prog.rsplit('/', 1)[-1]
if name.startswith('flag-'):
    print(json.dumps({
        "name": name,
        "verdict": "model-only-violation",
        "violation": {"class": "G1", "pc": 3},
    }))
    sys.exit(1)
if name.startswith('unsupported-'):
    print(json.dumps({"name": name, "verdict": "unsupported"}))
    sys.exit(0)
print(json.dumps({"name": name, "verdict": "no-gap-found"}))
sys.exit(0)
"""


class ValidateRuntimeCorpusTests(unittest.TestCase):
    def make_corpus(self, root: Path) -> None:
        corpus = root / "corpus"
        programs = corpus / "programs"
        programs.mkdir(parents=True)
        rows = [
            {"id": "clean-a", "expected": "ACCEPT"},
            {"id": "clean-b", "expected": "VERBOSE_ACCEPT"},
            {"id": "flag-a", "expected": "ACCEPT"},
            {"id": "unsupported-a", "expected": "ACCEPT"},
            # non-ACCEPT expectations are ignored entirely
            {"id": "reject-a", "expected": "REJECT"},
        ]
        (corpus / "manifest.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n"
        )
        for row in rows:
            (programs / f"{row['id']}.bin").write_bytes(b"\x00" * 8)

    def make_stub(self, root: Path) -> Path:
        stub = root / "stub-gap-find"
        stub.write_text(STUB_BIN)
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        return stub

    def run_tool(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = validate_runtime_corpus.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_false_positive_rate_and_json_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_corpus(root)
            stub = self.make_stub(root)
            out = root / "runtime-kpi.json"
            code, stdout, stderr = self.run_tool(
                [
                    "--corpus",
                    str(root / "corpus"),
                    "--bin",
                    str(stub),
                    "--json",
                    str(out),
                ]
            )
            # one flagged program is a false positive: exit 1
            self.assertEqual(code, 1, stderr)
            self.assertIn("flagged=1", stdout)
            self.assertIn("false_positive_rate=0.2500", stdout)
            artifact = json.loads(out.read_text())
            self.assertEqual(artifact["total"], 4)
            self.assertEqual(artifact["flagged"], 1)
            self.assertEqual(artifact["unsupported"], 1)
            self.assertEqual(artifact["clean"], 2)
            self.assertEqual(artifact["false_positive_rate"], 0.25)

    def test_clean_corpus_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_corpus(root)
            stub = self.make_stub(root)
            manifest = root / "corpus" / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps({"id": f"clean-{i}", "expected": "ACCEPT"})
                    for i in range(3)
                )
                + "\n"
            )
            for i in range(3):
                (root / "corpus" / "programs" / f"clean-{i}.bin").write_bytes(b"\x00")
            out = root / "runtime-kpi.json"
            code, stdout, _ = self.run_tool(
                [
                    "--corpus",
                    str(root / "corpus"),
                    "--bin",
                    str(stub),
                    "--json",
                    str(out),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("false_positive_rate=0.0000", stdout)
            self.assertEqual(
                json.loads(out.read_text())["false_positive_rate"], 0.0
            )


if __name__ == "__main__":
    unittest.main()
