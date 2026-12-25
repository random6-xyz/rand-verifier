"""Unit tests for tools/validate_kernel_column.py (#175).

The validator gates kernel-column provenance before a recorded column is
consumed by ``replay --kernel-column``; these tests cover the accepted
schema, every rejection class (UTF-8/JSON, missing or mismatched
provenance, duplicate ids, malformed verdicts) and the CLI exit contract.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = TOOLS_DIR / "validate_kernel_column.py"
spec = importlib.util.spec_from_file_location("validate_kernel_column", MODULE_PATH)
validator = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(validator)

COMMIT = "a30c772627b2ef4bc715332b1b04938a914556cd"
VERSION = "Linux version 7.2.0-rc6 (gcc 14.2.0) #1 SMP"
RELEASE = "7.2.0-rc6"


def column_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "basic__000",
        "verdict": "ACCEPT",
        "message": None,
        "kernel_commit": COMMIT,
        "kernel_version": VERSION,
        "kernel_release": RELEASE,
    }
    row.update(overrides)
    return row


def jsonl(*rows: dict[str, object]) -> list[str]:
    return [json.dumps(row, sort_keys=True) for row in rows]


class ValidColumnTests(unittest.TestCase):
    def test_valid_rows_and_extra_fields(self) -> None:
        lines = jsonl(
            column_row(extra_field="ignored", errno=None, caps="priv"),
            column_row(
                id="basic__001",
                verdict="REJECT",
                message="invalid read from stack off -8",
                insn_idx=3,
                errno=13,
            ),
        )
        rows, errors = validator.validate_lines(lines, source="column.jsonl")
        self.assertEqual(errors, [])
        self.assertEqual([row["id"] for row in rows], ["basic__000", "basic__001"])

    def test_optional_nr_cpu_ids_accepted_and_must_agree(self) -> None:
        rows, errors = validator.validate_lines(
            jsonl(column_row(nr_cpu_ids=1), column_row(id="basic__001", nr_cpu_ids=None))
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 2)

        _, errors = validator.validate_lines(jsonl(column_row(nr_cpu_ids=0)))
        self.assertTrue(any("nr_cpu_ids" in err for err in errors))

        _, errors = validator.validate_lines(jsonl(column_row(nr_cpu_ids="1")))
        self.assertTrue(any("nr_cpu_ids" in err for err in errors))

        _, errors = validator.validate_lines(
            jsonl(column_row(nr_cpu_ids=1), column_row(id="basic__001", nr_cpu_ids=2))
        )
        self.assertTrue(any("nr_cpu_ids mismatch" in err for err in errors))

    def test_message_and_insn_idx_are_optional(self) -> None:
        row = column_row()
        row.pop("message")
        rows, errors = validator.validate_lines(jsonl(row))
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 1)

    def test_expected_commit_and_version_match(self) -> None:
        lines = jsonl(column_row())
        _, errors = validator.validate_lines(
            lines,
            expected_kernel_commit=COMMIT,
            expected_kernel_version=RELEASE,
        )
        self.assertEqual(errors, [])

    def test_expected_commit_accepts_abbreviated_prefix(self) -> None:
        lines = jsonl(column_row(kernel_commit="a30c772627b2"))
        _, errors = validator.validate_lines(
            lines, expected_kernel_commit=COMMIT
        )
        self.assertEqual(errors, [])

    def test_expected_version_accepts_bare_recorded_version(self) -> None:
        lines = jsonl(column_row(kernel_version="7.2.0-rc6"))
        _, errors = validator.validate_lines(
            lines, expected_kernel_version="7.2.0-rc6"
        )
        self.assertEqual(errors, [])

    def test_validate_file_and_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "column.jsonl"
            path.write_text("\n".join(jsonl(column_row())) + "\n\n")
            rows, errors = validator.validate_file(path)
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 1)


class JsonStructureTests(unittest.TestCase):
    def test_invalid_json_reports_line(self) -> None:
        lines = [json.dumps(column_row()), '{"id": "broken"']
        rows, errors = validator.validate_lines(lines, source="bad.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertTrue(any("bad.jsonl:2: invalid JSON" in e for e in errors), errors)

    def test_non_object_row_rejected(self) -> None:
        _, errors = validator.validate_lines([json.dumps([column_row()])])
        self.assertTrue(any("must be a JSON object" in e for e in errors), errors)

    def test_non_standard_json_constants_rejected(self) -> None:
        _, errors = validator.validate_lines(['{"id": NaN}'])
        self.assertTrue(any("invalid JSON" in e for e in errors), errors)

    def test_duplicate_json_keys_rejected(self) -> None:
        line = (
            '{"id":"a","verdict":"ACCEPT","kernel_commit":"%s",'
            '"kernel_commit":"%s","kernel_version":"v","kernel_release":"r"}'
            % (COMMIT, COMMIT)
        )
        _, errors = validator.validate_lines([line])
        self.assertTrue(any("duplicate JSON key" in e for e in errors), errors)

    def test_invalid_utf8_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "column.jsonl"
            path.write_bytes(b"\xff\xfe" + json.dumps(column_row()).encode() + b"\n")
            rows, errors = validator.validate_file(path)
        self.assertEqual(rows, [])
        self.assertTrue(any("invalid UTF-8" in e for e in errors), errors)

    def test_utf8_bom_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "column.jsonl"
            path.write_bytes(b"\xef\xbb\xbf" + json.dumps(column_row()).encode())
            _, errors = validator.validate_file(path)
        self.assertTrue(any("byte-order mark" in e for e in errors), errors)

    def test_empty_column_rejected(self) -> None:
        rows, errors = validator.validate_lines(["\n", "  \n"])
        self.assertEqual(rows, [])
        self.assertTrue(any("no kernel-column rows" in e for e in errors), errors)


class RowFieldTests(unittest.TestCase):
    def test_missing_and_empty_id_rejected(self) -> None:
        missing = column_row()
        missing.pop("id")
        _, errors = validator.validate_lines(jsonl(missing))
        self.assertTrue(any("missing required field 'id'" in e for e in errors), errors)
        _, errors = validator.validate_lines(jsonl(column_row(id="  ")))
        self.assertTrue(any("field 'id' must be a non-empty string" in e for e in errors), errors)

    def test_duplicate_ids_rejected(self) -> None:
        lines = jsonl(column_row(), column_row(verdict="REJECT", message="bad"))
        _, errors = validator.validate_lines(lines, source="dup.jsonl")
        self.assertTrue(
            any("dup.jsonl:2: duplicate id 'basic__000'" in e for e in errors),
            errors,
        )

    def test_missing_and_invalid_verdict_rejected(self) -> None:
        missing = column_row()
        missing.pop("verdict")
        _, errors = validator.validate_lines(jsonl(missing))
        self.assertTrue(any("missing required field 'verdict'" in e for e in errors), errors)
        for bad in ("accept", "MAYBE", "VERBOSE_ACCEPT", 1, None):
            with self.subTest(verdict=bad):
                _, errors = validator.validate_lines(jsonl(column_row(verdict=bad)))
                self.assertTrue(any("invalid verdict" in e for e in errors), errors)

    def test_message_type_checked(self) -> None:
        _, errors = validator.validate_lines(jsonl(column_row(message=123)))
        self.assertTrue(any("field 'message'" in e for e in errors), errors)

    def test_insn_idx_type_checked(self) -> None:
        for bad in (-1, "0", True, 1.5):
            with self.subTest(insn_idx=bad):
                _, errors = validator.validate_lines(jsonl(column_row(insn_idx=bad)))
                self.assertTrue(any("field 'insn_idx'" in e for e in errors), errors)
        _, errors = validator.validate_lines(jsonl(column_row(insn_idx=0)))
        self.assertEqual(errors, [])


class ProvenanceTests(unittest.TestCase):
    def test_missing_provenance_fields_rejected(self) -> None:
        for field in validator.PROVENANCE_FIELDS:
            with self.subTest(field=field):
                row = column_row()
                row.pop(field)
                _, errors = validator.validate_lines(jsonl(row), source="prov.jsonl")
                self.assertTrue(
                    any(
                        f"prov.jsonl:1: missing required provenance field '{field}'" in e
                        for e in errors
                    ),
                    errors,
                )

    def test_empty_or_wrong_type_provenance_rejected(self) -> None:
        for field in validator.PROVENANCE_FIELDS:
            for bad in ("", "   ", None, 42, ["x"]):
                with self.subTest(field=field, value=bad):
                    _, errors = validator.validate_lines(jsonl(column_row(**{field: bad})))
                    self.assertTrue(
                        any(
                            f"provenance field '{field}' must be a non-empty string" in e
                            for e in errors
                        ),
                        errors,
                    )

    def test_malformed_kernel_commit_rejected(self) -> None:
        for bad in ("abc123", "not-a-sha", "a30c772627b2ef4bc715332b1b04938a914556cd0", "xyz12345"):
            with self.subTest(commit=bad):
                _, errors = validator.validate_lines(jsonl(column_row(kernel_commit=bad)))
                self.assertTrue(any("malformed kernel_commit" in e for e in errors), errors)

    def test_control_characters_rejected(self) -> None:
        _, errors = validator.validate_lines(jsonl(column_row(kernel_version="v\n2")))
        self.assertTrue(any("control characters" in e for e in errors), errors)

    def test_expected_commit_mismatch_rejected(self) -> None:
        _, errors = validator.validate_lines(
            jsonl(column_row()),
            expected_kernel_commit="deadbeef",
        )
        self.assertTrue(
            any("does not match expected 'deadbeef'" in e for e in errors), errors
        )

    def test_expected_version_mismatch_rejected(self) -> None:
        _, errors = validator.validate_lines(
            jsonl(column_row()),
            expected_kernel_version="7.3.0-rc1",
        )
        self.assertTrue(
            any("does not match expected '7.3.0-rc1'" in e for e in errors), errors
        )

    def test_inconsistent_provenance_across_rows_rejected(self) -> None:
        lines = jsonl(
            column_row(),
            column_row(
                id="basic__001",
                verdict="REJECT",
                message="bad",
                kernel_commit="deadbeef",
                kernel_version="Linux version 7.3.0-rc1 (gcc) #1",
                kernel_release="7.3.0-rc1",
            ),
        )
        _, errors = validator.validate_lines(lines, source="mixed.jsonl")
        text = "\n".join(errors)
        self.assertIn("mixed.jsonl:2: provenance mismatch: kernel_commit", text)
        self.assertIn("provenance mismatch: kernel_version", text)
        self.assertIn("provenance mismatch: kernel_release", text)

    def test_abbreviated_commit_prefixes_consistent_across_rows(self) -> None:
        lines = jsonl(
            column_row(kernel_commit=COMMIT),
            column_row(
                id="basic__001",
                verdict="REJECT",
                message="bad",
                kernel_commit="a30c772627b2",
            ),
        )
        _, errors = validator.validate_lines(lines)
        self.assertEqual(errors, [])


class CliTests(unittest.TestCase):
    def _write(self, directory: str, content: str | bytes) -> Path:
        path = Path(directory) / "column.jsonl"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
        return path

    def _run(self, *args: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(MODULE_PATH), *(str(arg) for arg in args)],
            capture_output=True,
            text=True,
        )

    def test_cli_valid_file_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "\n".join(jsonl(column_row())) + "\n")
            result = self._run(
                path,
                "--expected-kernel-commit",
                COMMIT,
                "--expected-kernel-version",
                RELEASE,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("kernel column ok", result.stdout)
        self.assertIn(COMMIT, result.stdout)

    def test_cli_column_option_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "\n".join(jsonl(column_row())) + "\n")
            result = self._run(
                "--column",
                path,
                "--kernel-commit",
                COMMIT,
                "--kernel-version",
                RELEASE,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_validation_error_exits_nonzero_with_clear_errors(self) -> None:
        row = column_row()
        row.pop("kernel_commit")
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "\n".join(jsonl(row)) + "\n")
            result = self._run(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing required provenance field 'kernel_commit'", result.stderr)
        self.assertIn(str(path), result.stderr)

    def test_cli_missing_file_exits_two(self) -> None:
        result = self._run("/nonexistent/kernel-column.jsonl")
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot read", result.stderr)

    def test_cli_requires_exactly_one_input(self) -> None:
        self.assertEqual(self._run().returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "\n".join(jsonl(column_row())) + "\n")
            result = self._run(path, "--column", path)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
