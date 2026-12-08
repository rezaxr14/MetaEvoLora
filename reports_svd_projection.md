# SVD component crossover: paired CPU diagnostic

This report compares factor interpolation with the fixed `svd_subspace` operator in the current implementation. The latter decomposes each parent's effective update and selects corresponding rank-indexed singular triplets from one parent or the other. It is distinct from effective-update interpolation followed by truncated SVD. This is a tensor-space synthetic diagnostic, not evidence about language-model or coding-agent performance.

The benchmark has 50 paired seeds. The reported intervals bootstrap per-seed factor-interpolation minus SVD-crossover differences (5,000 resamples, base seed 2026). Positive target-distance differences favor factor interpolation. Positive retention differences mean the factor-interpolated child is closer to its parent under the benchmark's normalized distance score.

| Metric | Factor interpolation mean | SVD component crossover mean | Paired difference (factor - SVD) | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| Retention score | 0.629915 | 0.507798 | 0.122117 | [0.070931, 0.174926] |
| Target error improvement | 4.786572e-7 | 1.578845e-8 | 4.628687e-7 | [4.414169e-7, 4.854760e-7] |
| Operator time (seconds) | 1.334307e-4 | 4.306139e-4 | -2.971833e-4 | [-3.841020e-4, -1.787470e-4] |

In this synthetic target setup, factor interpolation moves closer to the target and retains more parent-relative distance than the SVD component crossover, while the latter costs more operator time at these small matrix sizes. The SVD operator remains basis-invariant in the separate equivalence experiment. None of these measurements estimate useful knowledge retention or downstream task success.

Reproduce the paired summaries from the checked-in benchmark CSV:

```bash
python - <<'PY'
import csv
from collections import defaultdict
from src.statistics.bootstrap import paired_bootstrap

by_seed = defaultdict(dict)
with open("experiments/results/operator_benchmark.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["operator"] in {"factor_interpolation", "svd_subspace"}:
            by_seed[int(row["seed"])][row["operator"]] = row
for metric in ("retention", "improvement", "elapsed_seconds"):
    left = [float(by_seed[seed]["factor_interpolation"][metric]) for seed in sorted(by_seed)]
    right = [float(by_seed[seed]["svd_subspace"][metric]) for seed in sorted(by_seed)]
    print(metric, paired_bootstrap(left, right, seed=2026))
PY
```
