# Rank-preserving SVD projection: CPU diagnostic

This is a paired re-analysis of the existing 50-seed synthetic operator
benchmark in `experiments/results/operator_benchmark.csv`. It compares direct
factor interpolation with interpolation in effective-weight space followed by
rank-4 SVD projection (`svd_subspace`). This is a tensor-space diagnostic,
not evidence about training or coding-agent performance.

The benchmark's retention score is
`1 - min(1, distance(child, parent) / (parent_error + 1e-12))`. Higher means
the child stayed closer to its parent relative to that seed's parent-to-target
error. Target improvement is `parent_error - child_error`; higher is better.
Paired intervals below bootstrap the per-seed factor-interpolation minus
SVD-projection difference (5,000 resamples, seed 2026).

| Metric | Factor interpolation mean | SVD projection mean | Paired difference (factor - SVD) | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| Retention score | 0.629915 | 0.724986 | -0.095071 | [-0.104793, -0.085771] |
| Target error improvement | 4.786572e-7 | 3.543657e-7 | 1.242914e-7 | [1.136108e-7, 1.350308e-7] |
| Operator time (seconds) | 9.444e-5 | 2.540e-4 | -1.595e-4 | [-2.062e-4, -1.227e-4] |

On this synthetic setup, SVD projection yields children that remain closer to
their parent under the benchmark's retention definition, while direct factor
interpolation more often moves toward the synthetic target. SVD projection
costs about 2.7 times as much operator time at these small matrix sizes.
These measures are scale- and setup-dependent; retention here is not a measure
of useful model knowledge. The result supports retaining both operators for
controlled experiments rather than treating projection as an unconditional
improvement.

Reproduce the aggregate from the checked-in benchmark CSV with:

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
