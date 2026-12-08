import tempfile
import unittest
from pathlib import Path

from src.statistics.operator_report import render


class OperatorReportTest(unittest.TestCase):
    def test_reports_uncertainty_and_positive_seed_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "benchmark.csv"
            source.write_text(
                "seed,family,operator,parent_error,child_error,improvement,retention,elapsed_seconds\n"
                "0,mutation,gaussian,1,0.5,0.5,0.8,0.01\n"
                "1,mutation,gaussian,1,1.5,-0.5,0.7,0.02\n",
                encoding="utf-8",
            )
            report = render(source, bootstrap_samples=100, seed=5)
        self.assertIn("95% bootstrap CI", report)
        self.assertIn("Positive seeds", report)
        self.assertIn("50%", report)
        self.assertIn("not adjusted", report)
        self.assertIn("Paired comparisons within operator families", report)
        self.assertIn("candidate minus baseline", report)

    def test_empty_benchmark_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "empty.csv"
            source.write_text("seed,family,operator,improvement,retention,elapsed_seconds\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no operator rows"):
                render(source)


if __name__ == "__main__":
    unittest.main()
