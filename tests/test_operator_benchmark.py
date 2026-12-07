import csv
import tempfile
import unittest
from pathlib import Path

from metaevolora.src.orchestration.operator_benchmark import run


class OperatorBenchmarkTest(unittest.TestCase):
    def test_writes_all_operator_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.csv"
            rows = run(seeds=2, output=path)
            self.assertEqual(len(rows), 2 * (6 + 6))
            with path.open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), len(rows))
            self.assertTrue(all("retention" in row for row in rows))

