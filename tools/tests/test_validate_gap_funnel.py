"""Unit tests for tools/validate_gap_funnel.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "validate_gap_funnel.py"
spec = importlib.util.spec_from_file_location("validate_gap_funnel", MODULE_PATH)
validate_gap_funnel = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(validate_gap_funnel)


def kernel_first_summary(**overrides):
    summary = {
        "funnel": "kernel-first",
        "kernel": "qemu",
        "programs": 5,
        "mini_accepted": 4,
        "mini_rejected": 1,
        "kernel_accept": 3,
        "kernel_reject": 1,
        "kernel_skipped": 1,
        "mini_rejected_kernel_accept": 1,
        "kernel_accept_violations": 1,
        "violations": 1,
        "kernel_reject_runtime_safe": 1,
    }
    summary.update(overrides)
    return summary


def kernel_rows():
    return [
        {"id": "a", "verdict": "ACCEPT", "message": None, "insn_idx": None, "errno": None},
        {"id": "b", "verdict": "ACCEPT", "message": None, "insn_idx": None, "errno": None},
        {"id": "c", "verdict": "ACCEPT", "message": None, "insn_idx": None, "errno": None},
        {"id": "d", "verdict": "REJECT", "message": "invalid mem access", "insn_idx": 3, "errno": 13},
    ]


def precision_rows():
    return [
        {
            "id": "d",
            "kernel_message": "invalid mem access",
            "insn_idx": 3,
            "prog_type": "SOCKET_FILTER",
            "source": "generated",
        }
    ]


def verdict_cache_rows():
    return [
        {
            "key": "0x1234",
            "kernel_tag": "bpf-next-7.4.0-rc7",
            "strict": True,
            "prog_flags": 0,
            "prog_type": "BPF_PROG_TYPE_SOCKET_FILTER",
            "verdict": "ACCEPT",
            "message": None,
            "insn_idx": None,
        }
    ]


class GapFunnelCliTests(unittest.TestCase):
    def run_cli(
        self,
        summary,
        *,
        kernel=None,
        precision=None,
        raw_summary=None,
        verdict_cache=None,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary_path = root / "summary.json"
            if raw_summary is not None:
                summary_path.write_text(raw_summary)
            else:
                summary_path.write_text(json.dumps(summary))
            argv = [str(summary_path)]
            if kernel is not None:
                kernel_path = root / "kernel.jsonl"
                kernel_path.write_text(
                    "".join(json.dumps(row) + "\n" for row in kernel)
                )
                argv += ["--kernel-jsonl", str(kernel_path)]
            if precision is not None:
                precision_path = root / "precision-candidates.jsonl"
                precision_path.write_text(
                    "".join(json.dumps(row) + "\n" for row in precision)
                )
                argv += ["--precision-candidates", str(precision_path)]
            if verdict_cache is not None:
                cache_path = root / "verdict-cache.jsonl"
                cache_path.write_text(
                    "".join(json.dumps(row) + "\n" for row in verdict_cache)
                )
                argv += ["--verdict-cache", str(cache_path)]
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = validate_gap_funnel.main(argv)
            return code, stdout.getvalue(), stderr.getvalue()

    def test_valid_kernel_first_with_columns(self) -> None:
        code, stdout, stderr = self.run_cli(
            kernel_first_summary(),
            kernel=kernel_rows(),
            precision=precision_rows(),
        )
        self.assertEqual(code, 0, stderr)
        self.assertIn("ok", stdout)

    def test_valid_legacy_summary_without_new_fields(self) -> None:
        summary = {
            "seed": 1,
            "iters": 200,
            "programs": 5,
            "mini_rejected": 1,
            "mini_accepted": 4,
            "kernel_accept": 3,
            "kernel_reject": 1,
            "kernel_skipped": 0,
            "no_gap_found": 3,
            "violations": 0,
            "unsupported": 0,
            "inconclusive": 0,
        }
        code, _, stderr = self.run_cli(summary)
        self.assertEqual(code, 0, stderr)

    def test_legacy_summary_without_kernel_counters_allows_column(self) -> None:
        summary = {
            "programs": 4,
            "mini_accepted": 0,
            "mini_rejected": 0,
            "violations": 0,
        }
        code, _, stderr = self.run_cli(summary, kernel=kernel_rows())
        self.assertEqual(code, 0, stderr)

    def test_rejects_negative_and_bool_counts(self) -> None:
        code, _, stderr = self.run_cli(kernel_first_summary(kernel_accept=-1))
        self.assertEqual(code, 1)
        self.assertIn("non-negative", stderr)
        code, _, stderr = self.run_cli(kernel_first_summary(kernel_accept=True))
        self.assertEqual(code, 1)
        self.assertIn("non-negative integer", stderr)

    def test_rejects_kernel_first_sum_mismatch(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(kernel_skipped=2)
        )
        self.assertEqual(code, 1)
        self.assertIn("kernel_accept+kernel_reject+kernel_skipped", stderr)

    def test_rejects_kernel_first_violations_mismatch(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(kernel_accept_violations=1, violations=2)
        )
        self.assertEqual(code, 1)
        self.assertIn("kernel_accept_violations", stderr)

    def test_accepts_exact_mini_rejected_kernel_accept_spelling(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(mini_rejected_kernel_accept=1)
        )
        self.assertEqual(code, 0, stderr)

    def test_missing_mini_rejected_kernel_accept_is_tolerated(self) -> None:
        summary = kernel_first_summary()
        del summary["mini_rejected_kernel_accept"]
        code, _, stderr = self.run_cli(summary)
        self.assertEqual(code, 0, stderr)

    def test_rejects_unknown_funnel_and_kernel(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(funnel="kernel-firstish")
        )
        self.assertEqual(code, 1)
        self.assertIn("funnel", stderr)
        code, _, stderr = self.run_cli(
            kernel_first_summary(kernel="gpu")
        )
        self.assertEqual(code, 1)
        self.assertIn("kernel", stderr)

    def test_rejects_duplicate_kernel_ids(self) -> None:
        rows = kernel_rows()
        rows[1]["id"] = "a"
        code, _, stderr = self.run_cli(kernel_first_summary(), kernel=rows)
        self.assertEqual(code, 1)
        self.assertIn("duplicate id", stderr)

    def test_rejects_invalid_verdict_and_infra_row(self) -> None:
        rows = kernel_rows()
        rows[0]["verdict"] = "SKIPPED"
        code, _, stderr = self.run_cli(kernel_first_summary(), kernel=rows)
        self.assertEqual(code, 1)
        self.assertIn("verdict must be ACCEPT or REJECT", stderr)

        rows = kernel_rows()
        rows[0]["message"] = "not-privileged errno=1"
        code, _, stderr = self.run_cli(kernel_first_summary(), kernel=rows)
        self.assertEqual(code, 1)
        self.assertIn("not-privileged", stderr)

        rows = kernel_rows()
        rows[0]["skip_reason"] = "timeout"
        code, _, stderr = self.run_cli(kernel_first_summary(), kernel=rows)
        self.assertEqual(code, 1)
        self.assertIn("skip_reason", stderr)

    def test_kernel_column_count_must_match_summary(self) -> None:
        rows = kernel_rows()[:-1]
        code, _, stderr = self.run_cli(kernel_first_summary(), kernel=rows)
        self.assertEqual(code, 1)
        self.assertIn("kernel_reject", stderr)
        self.assertIn("mismatch", stderr)

    def test_precision_candidates_count_and_duplicates(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(),
            kernel=kernel_rows(),
            precision=[],
        )
        self.assertEqual(code, 1)
        self.assertIn("kernel_reject_runtime_safe", stderr)

        dup = precision_rows() + precision_rows()
        code, _, stderr = self.run_cli(
            kernel_first_summary(kernel_reject_runtime_safe=2),
            kernel=kernel_rows(),
            precision=dup,
        )
        self.assertEqual(code, 1)
        self.assertIn("duplicate id", stderr)

    def test_kpi_block_accepts_valid_and_null_ratios(self) -> None:
        summary = kernel_first_summary(
            kpi={
                "kernel_accept_yield": 0.6,
                "runtime_violation_yield": 1 / 3,
                "feature_coverage": {
                    "input_channels": ["ctx", "packet"],
                    "helper_ids": [1, 2],
                    "invariant_classes": ["G1"],
                },
                "input_search_secs": 1.5,
                "input_search_ms_per_candidate": 300.0,
                "confirmation_ratio": 1.0,
                "false_positive_rate": None,
            }
        )
        code, _, stderr = self.run_cli(summary)
        self.assertEqual(code, 0, stderr)

    def test_kpi_block_rejects_bad_ratios_and_types(self) -> None:
        base = {
            "kernel_accept_yield": 0.6,
            "runtime_violation_yield": None,
            "feature_coverage": None,
            "input_search_secs": 0.0,
            "confirmation_ratio": None,
            "false_positive_rate": None,
        }
        bad = dict(base, kernel_accept_yield=1.5)
        code, _, stderr = self.run_cli(kernel_first_summary(kpi=bad))
        self.assertEqual(code, 1)
        self.assertIn("kernel_accept_yield", stderr)

        bad = dict(base, input_search_secs=-1)
        code, _, stderr = self.run_cli(kernel_first_summary(kpi=bad))
        self.assertEqual(code, 1)
        self.assertIn("input_search_secs", stderr)

        missing = dict(base)
        del missing["confirmation_ratio"]
        code, _, stderr = self.run_cli(kernel_first_summary(kpi=missing))
        self.assertEqual(code, 1)
        self.assertIn("missing required field", stderr)

        bad = dict(base, feature_coverage={"helper_ids": ["x"]})
        code, _, stderr = self.run_cli(kernel_first_summary(kpi=bad))
        self.assertEqual(code, 1)
        self.assertIn("helper_ids", stderr)

    def test_by_status_agrees_with_classic_counters(self) -> None:
        summary = kernel_first_summary(
            by_status={
                "kernel-accept+runtime-violation": 1,
                "kernel-reject+runtime-safe": 1,
            },
            by_signature={"G1|pc=3|insn=r1 += #": 2},
        )
        code, _, stderr = self.run_cli(summary)
        self.assertEqual(code, 0, stderr)

        code, _, stderr = self.run_cli(
            kernel_first_summary(
                by_status={"kernel-accept+runtime-violation": 2},
            )
        )
        self.assertEqual(code, 1)
        self.assertIn("status count mismatch", stderr)

        code, _, stderr = self.run_cli(
            kernel_first_summary(by_status={"not-a-status": 1})
        )
        self.assertEqual(code, 1)
        self.assertIn("not a P2-2 finding status", stderr)

        code, _, stderr = self.run_cli(
            kernel_first_summary(by_status={"kernel-reject+runtime-safe": -1})
        )
        self.assertEqual(code, 1)
        self.assertIn("non-negative", stderr)

        # model-only must be violations - kernel_accept_violations
        code, _, stderr = self.run_cli(
            {
                "funnel": "legacy",
                "programs": 4,
                "violations": 2,
                "kernel_accept_violations": 0,
                "by_status": {"model-only": 1},
            }
        )
        self.assertEqual(code, 1)
        self.assertIn("model-only", stderr)

    def test_by_signature_rejects_empty_keys(self) -> None:
        code, _, stderr = self.run_cli(
            kernel_first_summary(by_signature={"": 1})
        )
        self.assertEqual(code, 1)
        self.assertIn("by_signature key", stderr)

    def test_verdict_cache_rows_validated(self) -> None:
        summary = kernel_first_summary(
            verdict_cache_hits=1,
            verdict_cache_entries=1,
        )
        code, _, stderr = self.run_cli(summary, verdict_cache=verdict_cache_rows())
        self.assertEqual(code, 0, stderr)

        rows = verdict_cache_rows()
        rows[0]["verdict"] = "SKIPPED"
        code, _, stderr = self.run_cli(summary, verdict_cache=rows)
        self.assertEqual(code, 1)
        self.assertIn("verdict must be ACCEPT or REJECT", stderr)

        rows = verdict_cache_rows() + verdict_cache_rows()
        code, _, stderr = self.run_cli(
            kernel_first_summary(
                verdict_cache_hits=2,
                verdict_cache_entries=2,
            ),
            verdict_cache=rows,
        )
        self.assertEqual(code, 1)
        self.assertIn("duplicate key", stderr)

        rows = verdict_cache_rows()
        rows[0]["message"] = "not-privileged errno=1"
        code, _, stderr = self.run_cli(summary, verdict_cache=rows)
        self.assertEqual(code, 1)
        self.assertIn("not-privileged", stderr)

        # summary/entries disagreement is a contract violation
        code, _, stderr = self.run_cli(
            kernel_first_summary(
                verdict_cache_hits=0,
                verdict_cache_entries=3,
            ),
            verdict_cache=verdict_cache_rows(),
        )
        self.assertEqual(code, 1)
        self.assertIn("verdict_cache_entries", stderr)

    def test_malformed_json_exit_1_and_missing_file_exit_2(self) -> None:
        code, _, stderr = self.run_cli(None, raw_summary="{not json")
        self.assertEqual(code, 1)
        self.assertIn("invalid JSON", stderr)

        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = validate_gap_funnel.main([str(Path(tmp) / "missing.json")])
            self.assertEqual(code, 2)
            self.assertIn("cannot read summary", stderr.getvalue())

    def test_invalid_jsonl_line_is_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary_path = root / "summary.json"
            summary_path.write_text(json.dumps(kernel_first_summary()))
            kernel_path = root / "kernel.jsonl"
            kernel_path.write_text("{broken\n")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = validate_gap_funnel.main(
                    [str(summary_path), "--kernel-jsonl", str(kernel_path)]
                )
            self.assertEqual(code, 1)
            self.assertIn("invalid JSON", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
