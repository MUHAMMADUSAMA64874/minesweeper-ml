"""Offline regression tests for the benchmark report."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from verify_results import LEVELS, RESULTS, check_level


class BenchmarkTests(unittest.TestCase):
    def test_published_reports(self):
        for level in LEVELS:
            with self.subTest(level=level):
                report = check_level(RESULTS, level)
                if level == "expert":
                    self.assertIn("Rules 196 | v1 265 | v2 389 wins (38.9%)", report)
                    self.assertIn("+19.3 pp vs rules, +12.4 pp vs v1", report)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.csv = self.directory / "comparison_expert.csv"
        self.summary = self.directory / "improvement_expert.json"
        for path in (self.csv, self.summary):
            path.write_bytes((RESULTS / path.name).read_bytes())

    def test_invalid_rows(self):
        original = self.csv.read_text(encoding="utf-8")
        for old, new, message in [
            ("loss_rate", "lost", "columns"),
            ("Rule-based", "Random", "duplicate"),
            ("Rule-based", "other", "missing Rule-based"),
            ("expert,Random", "beginner,Random", "level or games"),
            ("Random,1000", "Random,999", "level or games"),
            ("0.389,0.611", "NaN,0.611", "invalid win/loss"),
            ("0.389,0.611", "0.389,0.711", "invalid win/loss"),
            ("0.389,0.611", "0.3895,0.6105", "fractional"),
            ("0.389,0.611", "0.390,0.610", "disagrees"),
        ]:
            with self.subTest(new=new):
                self.csv.write_text(original.replace(old, new, 1), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    check_level(self.directory, "expert")

    def test_stale_paired_difference(self):
        data = json.loads(self.summary.read_text(encoding="utf-8"))
        data["diff"]["mean"] = 0.193  # This is v2 vs rules, not v2 vs v1.
        self.summary.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "diff.mean"):
            check_level(self.directory, "expert")

    def test_cli_reports_missing_data(self):
        run = subprocess.run(
            [sys.executable, "-I", str(RESULTS.parent / "verify_results.py"),
             "--results", str(self.directory)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn("improvement_beginner.json", run.stderr)
        self.assertNotIn("Traceback", run.stderr)
