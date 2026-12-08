# Fixed operator CPU benchmark

This diagnostic uses synthetic low-rank target updates and measures tensor-space behavior only. It does not measure language-model or coding-agent performance.

Improvement intervals are percentile bootstrap 95% confidence intervals over seeds (5000 resamples, base seed 2026). Intervals are descriptive and are not adjusted for testing multiple operators.

| Family | Operator | Seeds | Mean improvement | 95% bootstrap CI | SD | Positive seeds | Mean retention | Mean time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| crossover | factor_interpolation | 50 | 4.78657e-07 | [4.51848e-07, 5.04813e-07] | 9.89267e-08 | 100% | 0.629915 | 9.44387e-05 |
| crossover | effective_interpolation | 50 | 3.54366e-07 | [3.31107e-07, 3.77284e-07] | 8.39441e-08 | 100% | 0.724986 | 0.000258903 |
| crossover | svd_subspace | 50 | 3.54366e-07 | [3.3026e-07, 3.76839e-07] | 8.39441e-08 | 100% | 0.724986 | 0.000253982 |
| mutation | component_masking | 50 | 2.00064e-07 | [1.72488e-07, 2.30236e-07] | 1.03451e-07 | 100% | 0.845809 | 0.000670359 |
| crossover | dare_merge | 50 | 2.1865e-08 | [-6.98435e-09, 5.13649e-08] | 1.04917e-07 | 60% | 0.265926 | 8.59692e-05 |
| mutation | svd_singular_value | 50 | 4.26866e-10 | [-8.81201e-10, 1.65463e-09] | 4.64978e-09 | 56% | 0.999951 | 0.000415424 |
| crossover | module_selective | 50 | -2.21712e-10 | [-3.26258e-08, 3.01012e-08] | 1.15033e-07 | 44% | 0.516443 | 6.31776e-05 |
| mutation | adaptive_magnitude | 50 | -2.44942e-10 | [-8.57912e-10, 3.62056e-10] | 2.22147e-09 | 44% | 0.999795 | 0.000145591 |
| mutation | layer_selective | 50 | -1.13081e-07 | [-1.29156e-07, -9.7511e-08] | 5.72828e-08 | 2% | 0.908261 | 8.03782e-05 |
| mutation | gaussian | 50 | -3.55808e-07 | [-3.87338e-07, -3.25728e-07] | 1.12183e-07 | 0% | 0.714319 | 0.00010881 |
| mutation | subspace_rotation | 50 | -3.55808e-07 | [-3.8761e-07, -3.24314e-07] | 1.12183e-07 | 0% | 0.714319 | 0.000295511 |
| crossover | extrapolative | 50 | -3.31993e-06 | [-3.48164e-06, -3.16239e-06] | 5.78194e-07 | 0% | 0.000000 | 6.59635e-05 |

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
