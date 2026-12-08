# LoRA basis-invariance experiment

This experiment reparameterizes each parent with an orthogonal basis change that leaves the effective update `B @ A` unchanged. It then compares offspring effective weights.

| Operator | Seeds | Mean difference | Median difference | Maximum difference |
|---|---:|---:|---:|---:|
| factor_interpolation | 1000 | 0.009176930311 | 0.00915683818 | 0.01406732714 |
| effective_interpolation | 1000 | 1.518651985e-09 | 1.470486011e-09 | 1.894473911e-08 |
| svd_subspace | 1000 | 2.183068925e-09 | 2.095862595e-09 | 1.849901565e-08 |

## Interpretation

Direct factor interpolation is basis-dependent. Effective-weight interpolation and SVD subspace crossover are invariant up to floating-point error in this controlled test. This supports evaluating canonicalized or effective-weight operators separately from direct factor crossover.
