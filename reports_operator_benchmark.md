# Fixed operator CPU benchmark

This diagnostic uses synthetic low-rank target updates and measures tensor-space behavior only. It does not measure language-model or coding-agent performance.

Improvement intervals are percentile bootstrap 95% confidence intervals over seeds (5000 resamples, base seed 2026). Intervals are descriptive and are not adjusted for testing multiple operators.

| Family | Operator | Seeds | Mean improvement | 95% bootstrap CI | SD | Positive seeds | Mean retention | Mean time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| crossover | factor_interpolation | 100 | 4.66122e-07 | [4.47657e-07, 4.85182e-07] | 9.69643e-08 | 100% | 0.631788 | 0.000117147 |
| crossover | effective_interpolation | 100 | 3.46831e-07 | [3.29571e-07, 3.63297e-07] | 8.50496e-08 | 100% | 0.718290 | 0.00031556 |
| mutation | component_masking | 100 | 1.93079e-07 | [1.72714e-07, 2.14806e-07] | 1.06088e-07 | 99% | 0.849413 | 0.000506098 |
| crossover | dare_merge | 100 | -9.34352e-11 | [-2.10815e-08, 2.20388e-08] | 1.10665e-07 | 49% | 0.257178 | 0.000137053 |
| mutation | subspace_rotation | 100 | -1.48966e-10 | [-3.19561e-10, 2.05342e-11] | 8.55875e-10 | 47% | 0.999718 | 0.000497182 |
| mutation | svd_singular_value | 100 | -2.99727e-10 | [-1.13012e-09, 5.26286e-10] | 4.30098e-09 | 47% | 0.999952 | 0.000473644 |
| mutation | adaptive_magnitude | 100 | -3.41736e-10 | [-7.51785e-10, 6.09455e-11] | 2.04452e-09 | 42% | 0.999799 | 0.000180785 |
| crossover | module_selective | 100 | -8.75896e-09 | [-2.86e-08, 1.12125e-08] | 1.03443e-07 | 44% | 0.504968 | 9.97198e-05 |
| crossover | svd_subspace | 100 | -9.80679e-09 | [-3.12956e-08, 1.10576e-08] | 1.06849e-07 | 49% | 0.481856 | 0.000459145 |
| mutation | layer_selective | 100 | -1.1545e-07 | [-1.2539e-07, -1.05678e-07] | 5.15634e-08 | 1% | 0.908449 | 0.000117695 |
| mutation | gaussian | 100 | -3.56544e-07 | [-3.76747e-07, -3.36501e-07] | 1.01856e-07 | 0% | 0.718166 | 0.00013633 |
| crossover | extrapolative | 100 | -3.24856e-06 | [-3.35243e-06, -3.13981e-06] | 5.38691e-07 | 0% | 0.000886 | 0.000102278 |

Positive-seed rate is the fraction of seeds with improvement greater than zero. Retention is the benchmark's normalized parent-distance score; it is not a measure of useful model knowledge.

## Paired comparisons within operator families

Differences are candidate minus baseline improvement, paired by seed. Intervals are descriptive and are not adjusted for multiple comparisons.

| Family | Operator | Baseline | Paired seeds | Mean difference | 95% paired bootstrap CI |
|---|---|---|---:|---:|---:|
| crossover | factor_interpolation | factor_interpolation | 100 | 0 | [0, 0] |
| crossover | module_selective | factor_interpolation | 100 | -4.74881e-07 | [-4.93453e-07, -4.57738e-07] |
| crossover | effective_interpolation | factor_interpolation | 100 | -1.19291e-07 | [-1.26191e-07, -1.12394e-07] |
| crossover | svd_subspace | factor_interpolation | 100 | -4.75929e-07 | [-4.93278e-07, -4.59486e-07] |
| crossover | dare_merge | factor_interpolation | 100 | -4.66216e-07 | [-4.84777e-07, -4.47817e-07] |
| crossover | extrapolative | factor_interpolation | 100 | -3.71468e-06 | [-3.83743e-06, -3.59446e-06] |
| mutation | gaussian | gaussian | 100 | 0 | [0, 0] |
| mutation | layer_selective | gaussian | 100 | 2.41094e-07 | [2.22976e-07, 2.60137e-07] |
| mutation | component_masking | gaussian | 100 | 5.49623e-07 | [5.21922e-07, 5.77942e-07] |
| mutation | svd_singular_value | gaussian | 100 | 3.56244e-07 | [3.36866e-07, 3.76481e-07] |
| mutation | subspace_rotation | gaussian | 100 | 3.56395e-07 | [3.36803e-07, 3.7659e-07] |
| mutation | adaptive_magnitude | gaussian | 100 | 3.56202e-07 | [3.36784e-07, 3.76444e-07] |
