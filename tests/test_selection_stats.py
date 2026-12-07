import unittest
from pathlib import Path
import tempfile

from metaevolora.src.genetic.selection import nsga2_select, pareto_front
from metaevolora.src.statistics.bootstrap import paired_bootstrap
from metaevolora.src.orchestration.runner import run


class SelectionStatsTest(unittest.TestCase):
    def test_pareto_front_and_selection(self):
        records = [
            {"seed": 0, "fitness": {"success": 0.8, "cost": 0.2}},
            {"seed": 1, "fitness": {"success": 0.7, "cost": 0.9}},
            {"seed": 2, "fitness": {"success": 0.9, "cost": 0.1}},
            {"seed": 3, "fitness": {"success": 0.6, "cost": 0.3}},
        ]
        front = pareto_front(records, ["success", "cost"])
        self.assertEqual({r["seed"] for r in front}, {0, 1, 2})
        self.assertEqual(len(nsga2_select(records, 3, ["success", "cost"])), 3)

    def test_paired_bootstrap(self):
        mean, low, high = paired_bootstrap([1, 2, 3], [0, 1, 1], seed=1, samples=1000)
        self.assertAlmostEqual(mean, 4 / 3)
        self.assertLess(low, mean)
        self.assertGreater(high, mean)

    def test_resumable_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pilot.json"
            first = run(1, 4, 3, output)
            second = run(3, 4, 3, output)
            self.assertEqual(first["generation"], 1)
            self.assertEqual(second["generation"], 3)
            self.assertEqual(len(second["events"]), 3)
            self.assertEqual(second["events"][0], first["events"][0])

