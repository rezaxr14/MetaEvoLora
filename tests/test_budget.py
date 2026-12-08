import unittest
import math

from src.orchestration.budget import ExperimentBudget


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

    def test_rejects_nonfinite_values_without_partial_update(self):
        budget = ExperimentBudget()
        with self.assertRaises(ValueError):
            budget.add(candidate_adapters=3, gpu_hours=math.nan)
        self.assertEqual(budget.candidate_adapters, 0)
        with self.assertRaises(ValueError):
            budget.add(gpu_hours=math.inf)
        with self.assertRaises(ValueError):
            budget.exceeds({"gpu_hours": math.nan})

    def test_rejects_non_budget_attributes_and_invalid_limits(self):
        budget = ExperimentBudget()
        with self.assertRaises(KeyError):
            budget.add(add=1)
        with self.assertRaises(KeyError):
            budget.exceeds({"to_dict": 0})
        with self.assertRaises(ValueError):
            budget.exceeds({"candidate_adapters": -1})

