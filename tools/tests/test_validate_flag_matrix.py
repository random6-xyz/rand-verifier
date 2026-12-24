"""Unit tests for tools/validate_flag_matrix.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "validate_flag_matrix.py"
spec = importlib.util.spec_from_file_location("validate_flag_matrix", MODULE_PATH)
validate_flag_matrix = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(validate_flag_matrix)


def row(row_id, verdict="ACCEPT", **fields):
    obj = {
        "id": row_id,
        "verdict": verdict,
        "message": None,
        "insn_idx": None,
        "errno": None,
        "prog_flags": "none",
        "caps": "cap-bpf",
        "prog_type": "SOCKET_FILTER",
    }
    if "flags" in fields and "prog_flags" not in fields:
        obj.pop("prog_flags")
    obj.update(fields)
    return obj


class FlagMatrixCliTests(unittest.TestCase):
    def run_cli(self, files, argv_extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index, rows in enumerate(files):
                path = root / f"matrix-{index}.jsonl"
                if isinstance(rows, str):
                    path.write_text(rows)
                else:
                    path.write_text(
                        "".join(json.dumps(item) + "\n" for item in rows)
                    )
                paths.append(path)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = validate_flag_matrix.main(
                    [str(p) for p in paths] + list(argv_extra)
                )
            report = None
            if stdout.getvalue().strip():
                try:
                    report = json.loads(stdout.getvalue())
                except json.JSONDecodeError:
                    report = None
            return code, stderr.getvalue(), report

    def test_valid_matrix_classifies_rows(self) -> None:
        rows = [
            row("good"),
            row("good", prog_flags="reg-invariants"),
            row("inv"),
            row(
                "inv",
                "REJECT",
                prog_flags="reg-invariants",
                message="REG INVARIANTS VIOLATION (x): bad r64",
                errno=14,
            ),
            row("flip"),
            row("flip", "REJECT", prog_flags="rnd-hi32", message="bad", errno=13),
            row(
                "diff",
                "REJECT",
                prog_flags="state-freq",
                message="other reason",
                errno=13,
            ),
            row("diff", "REJECT", message="first reason", errno=13),
            row("unsup"),
            row(
                "unsup",
                "REJECT",
                prog_flags="state-freq",
                message="invalid argument",
                errno=22,
            ),
            row("only-flag", prog_flags="rnd-hi32"),
        ]
        code, stderr, report = self.run_cli([rows])
        self.assertEqual(code, 0, stderr)
        self.assertTrue(report["valid"])
        classes = report["classifications"]
        self.assertEqual(classes["baseline"], 5)
        self.assertEqual(classes["agree"], 1)
        self.assertEqual(classes["flag-only-invariant-candidate"], 1)
        self.assertEqual(classes["flag-only-verdict-candidate"], 1)
        self.assertEqual(classes["flag-only-message-diff"], 1)
        self.assertEqual(classes["unsupported-flag"], 1)
        self.assertEqual(classes["no-baseline"], 1)
        self.assertEqual({flip["id"] for flip in report["flips"]}, {"inv", "flip"})
        self.assertEqual(len(report["uncomparable"]), 1)
        # group by (caps, flags, prog_type)
        keys = {
            (group["caps"], group["flags"], group["prog_type"])
            for group in report["groups"]
        }
        self.assertIn(("cap-bpf", "none", "SOCKET_FILTER"), keys)
        self.assertIn(("cap-bpf", "reg-invariants", "SOCKET_FILTER"), keys)

    def test_merges_multiple_files_and_baseline_aliases(self) -> None:
        file_a = [
            row("a", prog_flags="none"),
            row("b", prog_flags="[]"),
            row("c", prog_flags="0"),
        ]
        file_b = [
            row("a", prog_flags="reg-invariants"),
            row("b", flags=4),
            row("c", flags="reg-invariants"),
        ]
        code, stderr, report = self.run_cli(
            [file_a, file_b], ["--known-good-ids", "a,b,c"]
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(report["rows"], 6)
        self.assertTrue(report["valid"])

    def test_flags_alias_int_and_both_fields_must_agree(self) -> None:
        rows = [
            row("a", flags=0),
            row("a", flags=128, prog_flags="reg-invariants"),
        ]
        code, stderr, report = self.run_cli([rows])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(report["classifications"]["agree"], 1)
        bad = [
            row("a", flags=4),
            row("a", flags=4, prog_flags="reg-invariants"),
        ]
        code, stderr, _ = self.run_cli([bad])
        self.assertEqual(code, 1)
        self.assertIn("conflicting flag fields", stderr)

    def test_infra_and_invalid_rows_rejected(self) -> None:
        cases = [
            ([row("a", "SKIPPED")], "ACCEPT or REJECT"),
            ([row("a", "REJECT", message="not-privileged errno=1")], "infrastructure"),
            ([row("a", skip_reason="timeout")], "skip_reason"),
            ([row("a", prog_flags="bad$token")], "invalid"),
            ([row("a", caps="root")], "caps"),
            ([row("a", use_unpriv=True, caps="cap-bpf")], "conflicts"),
            ([row("a", insn_idx=-1)], "insn_idx"),
            ([row("a", errno="13")], "errno"),
            ([row("a", kernel_commit="xyz")], "kernel_commit"),
            ([row("a"), row("a")], "duplicate matrix row"),
        ]
        for rows, token in cases:
            with self.subTest(token=token, rows=rows):
                code, stderr, report = self.run_cli([rows])
                self.assertEqual(code, 1)
                self.assertFalse(report["valid"])
                self.assertIn(token, stderr)

    def test_invalid_json_and_empty_matrix(self) -> None:
        code, stderr, _ = self.run_cli(["{broken json\n"])
        self.assertEqual(code, 1)
        self.assertIn("invalid JSON", stderr)
        code, stderr, _ = self.run_cli(["\n\n"])
        self.assertEqual(code, 1)
        self.assertIn("no matrix rows", stderr)

    def test_missing_file_exit_2(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = validate_flag_matrix.main(
                [str(Path("/tmp/does-not-exist-matrix.jsonl"))]
            )
        self.assertEqual(code, 2)
        self.assertIn("not found", stderr.getvalue())

    def test_known_good_ids_gate_fails_on_accept_flip(self) -> None:
        rows = [
            row("good"),
            row("good", "REJECT", prog_flags="reg-invariants", message="bad", errno=13),
            row("other"),
            row("other", "REJECT", prog_flags="reg-invariants", message="bad", errno=13),
        ]
        code, stderr, report = self.run_cli(
            [rows], ["--known-good-ids", "good"]
        )
        self.assertEqual(code, 1)
        self.assertTrue(report["gate_failed"])
        self.assertEqual([f["id"] for f in report["known_good_flips"]], ["good"])
        self.assertIn("known-good ACCEPT flip", stderr)

        # Without known-good ids, flag flips are reported but not a gate failure.
        code, stderr, report = self.run_cli([rows])
        self.assertEqual(code, 0, stderr)
        self.assertFalse(report["gate_failed"])
        self.assertEqual(len(report["flips"]), 2)

    def test_known_good_ids_file_and_unsupported_flag_not_flip(self) -> None:
        rows = [
            row("good"),
            row(
                "good",
                "REJECT",
                prog_flags="state-freq",
                message="invalid argument",
                errno=22,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ids_file = Path(tmp) / "known.txt"
            ids_file.write_text("# known good\ngood\n")
            stdout = io.StringIO()
            stderr = io.StringIO()
            matrix = Path(tmp) / "m.jsonl"
            matrix.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = validate_flag_matrix.main(
                    [
                        str(matrix),
                        "--known-good-ids-file",
                        str(ids_file),
                    ]
                )
        self.assertEqual(code, 0, stderr.getvalue())
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["known_good"], ["good"])
        self.assertEqual(report["known_good_flips"], [])
        self.assertEqual(report["classifications"]["unsupported-flag"], 1)

    def test_baseline_all_accept_gate(self) -> None:
        rows = [
            row("good"),
            row("good", "REJECT", prog_flags="rnd-hi32", message="bad", errno=13),
            row("bad", "REJECT", message="rejected at baseline", errno=13),
            row("bad", "ACCEPT", prog_flags="rnd-hi32"),
        ]
        code, stderr, report = self.run_cli(
            [rows], ["--baseline-all-accept"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(report["known_good"], ["good"])
        self.assertEqual([f["id"] for f in report["known_good_flips"]], ["good"])
        self.assertEqual(
            report["classifications"]["flag-only-verdict-candidate"], 2
        )
        self.assertIn("known-good ACCEPT flip", stderr)

    def test_known_good_baseline_reject_fails_gate(self) -> None:
        rows = [
            row("good", "REJECT", message="bad", errno=13),
        ]
        code, stderr, report = self.run_cli(
            [rows], ["--known-good-ids", "good"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(len(report["known_good_baseline_failures"]), 1)
        self.assertIn("baseline not ACCEPT", stderr)

    def test_known_good_missing_id_does_not_fail_gate(self) -> None:
        rows = [row("present")]
        code, stderr, report = self.run_cli(
            [rows], ["--known-good-ids", "present,absent"]
        )
        self.assertEqual(code, 0, stderr)
        self.assertEqual(report["known_good_missing"], ["absent"])


if __name__ == "__main__":
    unittest.main()
