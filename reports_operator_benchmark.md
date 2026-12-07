# Fixed operator CPU benchmark

This diagnostic uses 50 random seeds and synthetic low-rank target updates. It measures tensor-space behavior only. It does not measure language-model or coding-agent performance.

| Family | Operator | Mean improvement | SD | Mean retention | Mean time (s) |
|---|---|---:|---:|---:|---:|
| crossover | factor_interpolation | 4.7865716e-07 | 9.7932457e-08 | 0.629915 | 0.000094 |
| crossover | svd_subspace | 3.5436574e-07 | 8.3100413e-08 | 0.724986 | 0.000254 |
| crossover | effective_interpolation | 3.5436574e-07 | 8.3100413e-08 | 0.724986 | 0.000259 |
| mutation | component_masking | 2.0006361e-07 | 1.0241117e-07 | 0.845809 | 0.000670 |
| crossover | dare_merge | 2.1865002e-08 | 1.0386215e-07 | 0.265926 | 0.000086 |
| mutation | svd_singular_value | 4.2686565e-10 | 4.6030437e-09 | 0.999951 | 0.000415 |
| crossover | module_selective | -2.2171207e-10 | 1.1387638e-07 | 0.516443 | 0.000063 |
| mutation | adaptive_magnitude | -2.449417e-10 | 2.1991442e-09 | 0.999795 | 0.000146 |
| mutation | layer_selective | -1.1308082e-07 | 5.6707098e-08 | 0.908261 | 0.000080 |
| mutation | gaussian | -3.5580786e-07 | 1.1105568e-07 | 0.714319 | 0.000109 |
| mutation | subspace_rotation | -3.5580788e-07 | 1.1105567e-07 | 0.714319 | 0.000296 |
| crossover | extrapolative | -3.3199345e-06 | 5.7238305e-07 | 0.000000 | 0.000066 |
