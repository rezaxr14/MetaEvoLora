import tempfile
import unittest
from pathlib import Path

from metaevolora.src.orchestration.basis_invariance import run


class BasisInvarianceTest(unittest.TestCase):
    def test_effective_operators_are_basis_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = run(3, Path(directory) / "basis.csv")
            by_operator = {}
            for row in rows:
                by_operator.setdefault(row["operator"], []).append(row["effective_difference"])
            self.assertGreater(max(by_operator["factor_interpolation"]), 1e-7)
            self.assertLess(max(by_operator["effective_interpolation"]), 1e-5)
            self.assertLess(max(by_operator["svd_subspace"]), 1e-5)

