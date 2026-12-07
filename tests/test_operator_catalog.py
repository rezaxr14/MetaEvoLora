import unittest

from metaevolora.operators.fixed.catalog import CROSSOVER_OPERATORS, MUTATION_OPERATORS, apply_crossover, apply_mutation
from metaevolora.src.genetic.lora import AdapterSpec, random_adapter


class OperatorCatalogTest(unittest.TestCase):
    def setUp(self):
        self.spec = AdapterSpec(rank=2, alpha=4)
        self.shapes = {"attn.q": (6, 5), "ffn.up": (8, 5)}
        self.left = random_adapter(self.shapes, self.spec, 10)
        self.right = random_adapter(self.shapes, self.spec, 11)

    def test_catalog_contains_planned_baselines(self):
        self.assertEqual(set(MUTATION_OPERATORS), {"gaussian", "layer_selective", "component_masking", "svd_singular_value", "subspace_rotation", "adaptive_magnitude"})
        self.assertEqual(set(CROSSOVER_OPERATORS), {"factor_interpolation", "module_selective", "effective_interpolation", "svd_subspace", "dare_merge", "extrapolative"})

    def test_every_catalog_operator_executes(self):
        for name in MUTATION_OPERATORS:
            child = apply_mutation(self.left, name, seed=100)
            self.assertEqual(child.spec, self.left.spec)
        for name in CROSSOVER_OPERATORS:
            child = apply_crossover(self.left, self.right, name, seed=101)
            self.assertEqual(child.spec, self.left.spec)

