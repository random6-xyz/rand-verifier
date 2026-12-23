"""Unit tests for tools/validate_claim_report.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "validate_claim_report.py"
spec = importlib.util.spec_from_file_location("validate_claim_report", MODULE_PATH)
validate_claim_report = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(validate_claim_report)


def valid_claim(**overrides):
    claim = {
        "kind": "claim-mismatch",
        "class": "G7",
        "pc": 12,
        "reg": 6,
        "claimed": {"umin": 0, "umax": 255},
        "actual": {"value": 256},
        "root_cause": "range-precision",
        "detail": "claimed 8-bit bound violated by 32-bit write",
    }
    claim.update(overrides)
    return claim


class ClaimReportCliTests(unittest.TestCase):
    def run_cli(self, reports, argv_extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index, report in enumerate(reports):
                path = root / f"report-{index}.json"
                if isinstance(report, str):
                    path.write_text(report)
                else:
                    path.write_text(json.dumps(report))
                paths.append(str(path))
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = validate_claim_report.main(paths + list(argv_extra))
            return code, stdout.getvalue(), stderr.getvalue()

    def test_non_claim_report_is_valid_by_default(self) -> None:
        code, _, stderr = self.run_cli([{"verdict": "no-gap", "class": "G3"}])
        self.assertEqual(code, 0, stderr)

    def test_non_claim_report_fails_require_claim(self) -> None:
        code, _, stderr = self.run_cli(
            [{"verdict": "no-gap"}], ["--require-claim"]
        )
        self.assertEqual(code, 1)
        self.assertIn("claim_violation", stderr)

    def test_null_claim_violation_is_treated_as_absent(self) -> None:
        code, _, _ = self.run_cli([{"claim_violation": None}])
        self.assertEqual(code, 0)
        code, _, _ = self.run_cli(
            [{"claim_violation": None}], ["--require-claim"]
        )
        self.assertEqual(code, 1)

    def test_valid_claim_match_g7_and_g3(self) -> None:
        for cls in ("G7", "G3"):
            with self.subTest(cls=cls):
                code, _, stderr = self.run_cli(
                    [{"verdict": "claim-mismatch", "claim_violation": valid_claim(**{"class": cls})}],
                    ["--require-claim"],
                )
                self.assertEqual(code, 0, stderr)

    def test_unsupported_extra_fields_are_allowed(self) -> None:
        claim = valid_claim(extra_field={"future": True})
        code, _, stderr = self.run_cli([{"claim_violation": claim}])
        self.assertEqual(code, 0, stderr)

    def test_rejects_wrong_kind_class_pc_reg(self) -> None:
        cases = [
            ({"kind": "runtime-gap"}, "kind"),
            ({"class": "G1"}, "class"),
            ({"pc": -1}, "pc"),
            ({"pc": True}, "pc"),
            ({"pc": "12"}, "pc"),
            ({"reg": -1}, "reg"),
            ({"reg": 11}, "reg"),
            ({"reg": False}, "reg"),
        ]
        for override, token in cases:
            with self.subTest(override=override):
                code, _, stderr = self.run_cli(
                    [{"claim_violation": valid_claim(**override)}]
                )
                self.assertEqual(code, 1)
                self.assertIn(token, stderr)

    def test_rejects_non_object_claimed_actual_and_empty_strings(self) -> None:
        cases = [
            ({"claimed": [1, 2]}, "claimed"),
            ({"actual": "value"}, "actual"),
            ({"root_cause": ""}, "root_cause"),
            ({"detail": "  "}, "detail"),
            ({"detail": 42}, "detail"),
        ]
        for override, token in cases:
            with self.subTest(override=override):
                code, _, stderr = self.run_cli(
                    [{"claim_violation": valid_claim(**override)}]
                )
                self.assertEqual(code, 1)
                self.assertIn(token, stderr)

    def test_rejects_partial_claim_objects(self) -> None:
        for field in validate_claim_report.REQUIRED_FIELDS:
            with self.subTest(missing=field):
                claim = valid_claim()
                del claim[field]
                code, _, stderr = self.run_cli([{"claim_violation": claim}])
                self.assertEqual(code, 1)
                self.assertIn(field, stderr)

    def test_rejects_non_object_claim(self) -> None:
        code, _, stderr = self.run_cli([{"claim_violation": "bad"}])
        self.assertEqual(code, 1)
        self.assertIn("claim_violation", stderr)

    def test_multiple_reports_and_bad_json(self) -> None:
        code, _, stderr = self.run_cli(
            [{"verdict": "clean"}, {"claim_violation": valid_claim()}]
        )
        self.assertEqual(code, 0, stderr)
        code, _, stderr = self.run_cli(
            [{"verdict": "clean"}, "{broken json"]
        )
        self.assertEqual(code, 1)
        self.assertIn("invalid JSON", stderr)

    def test_missing_file_exit_2(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = validate_claim_report.main(["/tmp/does-not-exist-report.json"])
        self.assertEqual(code, 2)
        self.assertIn("cannot read", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
