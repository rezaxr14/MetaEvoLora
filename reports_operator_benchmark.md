# Fixed operator CPU benchmark

This diagnostic uses synthetic low-rank target updates and measures tensor-space behavior only. It does not measure language-model or coding-agent performance.

Improvement intervals are percentile bootstrap 95% confidence intervals over seeds (5000 resamples, base seed 2026). Intervals are descriptive and are not adjusted for testing multiple operators.

| Family | Operator | Seeds | Mean improvement | 95% bootstrap CI | SD | Positive seeds | Mean retention | Mean time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| crossover | adaptive_magnitude | 50 | 3.55563e-07 | [3.2573e-07, 3.85674e-07] | 5.78194e-07 | 0% | 0.000000 | 6.59635e-05 |
| crossover | extrapolative | 50 | -3.79859e-06 | [-3.98397e-06, -3.61486e-06] | 5.78194e-07 | 0% | 0.000000 | 6.59635e-05 |

Positive-seed rate is the fraction of seeds with improvement greater than zero. Retention is the benchmark's normalized parent-distance score; it is not a measure of useful model knowledge.

## Paired comparisons within operator families

Differences are candidate minus baseline improvement, paired by seed. Intervals are descriptive and are not adjusted for multiple comparisons.

| Family | Operator | Baseline | Paired seeds | Mean difference | 95% paired bootstrap CI |
|---|---|---|---:|---:|---:|
| crossover | factor_interpolation | factor_interpolation | 50 | 0 | [0, 0] |
| crossover | module_selective | factor_interpolation | 50 | -4.78879e-07 | [-5.03956e-07, -4.56009e-07] |
| crossover | effective_interpolation | factor_interpolation | 50 | -1.24291e-07 | [-1.35437e-07, -1.13652e-07] |
| crossover | svd_subspace | factor_interpolation | 50 | -1.24291e-07 | [-1.34912e-07, -1.13756e-07] |
| crossover | dare_merge | factor_interpolation | 50 | -4.56792e-07 | [-4.82575e-07, -4.30595e-07] |
| crossover | extrapolative | factor_interpolation | 50 | -3.79859e-06 | [-3.98397e-06, -3.61486e-06] |
| mutation | gaussian | gaussian | 50 | 0 | [0, 0] |
| mutation | layer_selective | gaussian | 50 | 2.42727e-07 | [2.15118e-07, 2.74234e-07] |
| mutation | component_masking | gaussian | 50 | 5.55871e-07 | [5.16616e-07, 5.96188e-07] |
| mutation | svd_singular_value | gaussian | 50 | 3.56235e-07 | [3.26599e-07, 3.87594e-07] |
| mutation | subspace_rotation | gaussian | 50 | -1.59162e-14 | [-4.09273e-14, 4.54747e-15] |
| mutation | adaptive_magnitude | gaussian | 50 | 3.55563e-07 | [3.2573e-07, 3.85674e-07] |
