import unittest

import numpy as np

from metaevolora.src.genetic.lora import (
    AdapterSpec,
    crossover,
    mutate,
    random_adapter,
    validate_adapter,
)


class LoRATest(unittest.TestCase):
    def setUp(self):
        self.spec = AdapterSpec(rank=3, alpha=6)
        self.shapes = {"attn.q": (7, 5), "ffn.up": (9, 5)}
        self.parent = random_adapter(self.shapes, self.spec, seed=4)

    def test_validation_and_shapes(self):
        validate_adapter(self.parent)
        for name, (a, b) in self.parent.factors.items():
            self.assertEqual(a.shape[0], 3)
            self.assertEqual(b.shape[1], 3)
            self.assertEqual(self.parent.effective(name).shape, self.shapes[name])

    def test_mutation_kinds_preserve_rank(self):
        for kind in ("gaussian", "layer_selective", "component_masking", "svd_singular_value", "subspace_rotation", "adaptive_magnitude"):
            child = mutate(self.parent, kind, seed=9)
            validate_adapter(child)
            self.assertEqual(child.spec, self.parent.spec)

    def test_crossovers_preserve_rank(self):
        other = random_adapter(self.shapes, self.spec, seed=5)
        for kind in ("factor_interpolation", "module_selective", "effective_interpolation", "svd_subspace", "dare_merge", "extrapolative"):
            child = crossover(self.parent, other, kind, seed=7)
            validate_adapter(child)

    def test_effective_interpolation_is_basis_invariant(self):
        other = random_adapter(self.shapes, self.spec, seed=5)
        child = crossover(self.parent, other, "effective_interpolation", seed=7)
        expected = 0.5 * self.parent.effective("attn.q") + 0.5 * other.effective("attn.q")
        self.assertLess(np.linalg.norm(child.effective("attn.q") - expected), 1e-3)


if __name__ == "__main__":
    unittest.main()
