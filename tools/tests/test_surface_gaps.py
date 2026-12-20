"""Unit tests for tools/surface-gaps.py (#171)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "surface-gaps.py"
spec = importlib.util.spec_from_file_location("surface_gaps", MODULE_PATH)
gaps = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(gaps)


REPORT = {
    "cases": [
        {"id": "a", "file": "calls.c", "finding": "surface-gap", "surface_gap": "unknown-helper"},
        {"id": "b", "file": "calls.c", "finding": "surface-gap", "surface_gap": "unknown-helper"},
        {"id": "c", "file": "ctx.c", "finding": "surface-gap", "surface_gap": "unmodeled-ctx"},
        {"id": "d", "file": "old.c", "finding": "surface-gap"},
        {"id": "e", "file": "ok.c", "finding": "agree"},
    ]
}


class BreakdownTests(unittest.TestCase):
    def test_counts_surface_gap_cases_by_kind(self) -> None:
        counts, files = gaps.surface_gap_breakdown(REPORT)
        self.assertEqual(counts["unknown-helper"], 2)
        self.assertEqual(counts["unmodeled-ctx"], 1)
        self.assertEqual(counts["unclassified"], 1)
        self.assertEqual(files["unknown-helper"]["calls.c"], 2)

    def test_ignores_non_surface_findings(self) -> None:
        counts, _ = gaps.surface_gap_breakdown(REPORT)
        self.assertNotIn("agree", counts)

    def test_cases_of_kind_filters(self) -> None:
        cases = gaps.cases_of_kind(REPORT, "unknown-helper")
        self.assertEqual([c["id"] for c in cases], ["a", "b"])

    def test_missing_field_is_not_silently_other(self) -> None:
        self.assertEqual(
            gaps.cases_of_kind(REPORT, "unclassified")[0]["id"], "d"
        )


if __name__ == "__main__":
    unittest.main()
