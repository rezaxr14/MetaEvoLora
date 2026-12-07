import unittest

from metaevolora.src.orchestration.budget import ExperimentBudget


class BudgetTest(unittest.TestCase):
    def test_accounting_and_limits(self):
        budget = ExperimentBudget()
        budget.add(candidate_adapters=4, environment_rollouts=8, gpu_hours=0.25)
        self.assertEqual(budget.to_dict()["candidate_adapters"], 4)
        self.assertFalse(budget.exceeds({"candidate_adapters": 4, "gpu_hours": 1}))
        self.assertTrue(budget.exceeds({"candidate_adapters": 3}))

    def test_rejects_unknown_or_negative(self):
        budget = ExperimentBudget()
        with self.assertRaises(KeyError):
            budget.add(unknown=1)
        with self.assertRaises(ValueError):
            budget.add(gpu_hours=-1)

