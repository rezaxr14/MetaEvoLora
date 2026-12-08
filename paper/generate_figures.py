"""Regenerate review figures from tracked CPU result CSV files."""
from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

MPLCONFIGDIR = Path(tempfile.gettempdir()) / "metaevolora-matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
XDG_CACHE_HOME = Path(tempfile.gettempdir()) / "metaevolora-cache"
XDG_CACHE_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_HOME))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.dpi": 220,
})


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".png", dir=path.parent
    )
    os.close(descriptor)
    try:
        fig.savefig(temporary_name, format="png", bbox_inches="tight")
        with open(temporary_name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    finally:
        plt.close(fig)


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    boxes = [
        (0.25, 2.05, 1.7, 1.15, "LoRA population", "frozen student +\nadapter candidates", "#dbeafe"),
        (2.35, 2.05, 1.8, 1.15, "Evidence packet", "diagnostics, history,\ndevelopment outcomes", "#e0f2fe"),
        (4.55, 2.05, 1.8, 1.15, "Teacher", "hypothesis +\noperator program", "#ede9fe"),
        (6.75, 2.05, 1.8, 1.15, "Validation boundary", "isolated runner +\ntensor checks", "#fef3c7"),
        (8.95, 2.05, 1.8, 1.15, "Offspring", "validated adapter +\noptional recovery", "#dcfce7"),
        (8.95, 0.30, 1.8, 1.15, "Task evaluation", "isolated repository +\nexecutable verifier", "#fee2e2"),
        (5.90, 0.30, 2.15, 1.15, "Archived outcome", "trace, score, costs,\nlineage and failures", "#f1f5f9"),
    ]
    centers = {}
    for x, y, w, h, title, body, color in boxes:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                           linewidth=1.2, edgecolor="#334155", facecolor=color)
        ax.add_patch(p)
        ax.text(x+w/2, y+h*0.68, title, ha="center", va="center", weight="bold", fontsize=10)
        ax.text(x+w/2, y+h*0.33, body, ha="center", va="center", fontsize=8.5)
        centers[title] = (x+w/2, y+h/2)

    def arrow(a, b, rad=0.0):
        ax.add_patch(FancyArrowPatch(centers[a], centers[b], arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.5, color="#475569",
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=44, shrinkB=44))
    arrow("LoRA population", "Evidence packet")
    arrow("Evidence packet", "Teacher")
    arrow("Teacher", "Validation boundary")
    arrow("Validation boundary", "Offspring")
    arrow("Offspring", "Task evaluation")
    arrow("Task evaluation", "Archived outcome")
    arrow("Archived outcome", "LoRA population", rad=-0.24)
    ax.text(7.65, 3.52, "No hidden tests, credentials, or host filesystem", ha="center", color="#92400e", fontsize=9)
    fig.tight_layout()
    save_figure(fig, OUT / "teacher_evolution_workflow.png")


def experiment_matrix() -> None:
    rows = [
        ("A  Base model", "Capability reference", 0),
        ("B  SFT + LoRA", "Gradient adaptation", 1),
        ("C  Continued AdamW", "More gradient updates", 1),
        ("D  Fixed evolution", "Population search", 2),
        ("E  Fixed LoRA operators", "Closest fixed search", 2),
        ("F  Derivative-free", "Optimizer family", 2),
        ("G  NSGA-II", "Diversity selection", 2),
        ("H  Teacher data", "Teacher-generated SFT", 3),
        ("I  Teacher recipe", "Training-code changes", 3),
        ("J  Teacher selection", "Select fixed operators", 4),
        ("K  Teacher authors", "Write/revise operators", 5),
    ]
    colors = ["#64748b", "#2563eb", "#0f766e", "#9333ea", "#c2410c", "#b91c1c"]
    stage = ["Reference", "Gradient", "Fixed search", "Teacher alternatives", "Teacher selection", "Teacher authorship"]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(-0.1, 5.8)
    ax.set_ylim(-0.7, len(rows)-0.3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xticks(range(6), stage, rotation=22, ha="right", fontsize=8)
    for i, (label, purpose, idx) in enumerate(rows):
        ax.scatter([idx], [i], s=150, color=colors[idx], zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(idx+0.16, i, purpose, va="center", fontsize=8, color="#334155")
    ax.set_title("Core comparison: what each condition isolates", loc="left", weight="bold", pad=14)
    ax.grid(axis="x", color="#cbd5e1", linewidth=0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Comparison dimension (categories overlap in interpretation)")
    fig.tight_layout()
    save_figure(fig, OUT / "experiment_matrix.png")


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: duplicate CSV column names")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: CSV contains no data rows")
    for line_number, row in enumerate(rows, start=2):
        if None in row or any(row.get(field) is None for field in required):
            raise ValueError(f"{path}:{line_number}: malformed CSV row")
    return rows


def _seed_value(path: Path, row: dict[str, str], line_number: int) -> int:
    try:
        seed = int(row["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: seed must be an integer") from exc
    if seed < 0:
        raise ValueError(f"{path}:{line_number}: seed cannot be negative")
    return seed


def _finite_value(path: Path, row: dict[str, str], field: str, line_number: int) -> float:
    try:
        value = float(row[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: {field} must be numeric") from exc
    if not np.isfinite(value):
        raise ValueError(f"{path}:{line_number}: {field} must be finite")
    return value


def basis_plot() -> None:
    path = ROOT / "experiments/results/basis_invariance.csv"
    rows = read_csv(path, {"seed", "operator", "effective_difference"})
    names = ["factor_interpolation", "effective_interpolation", "svd_subspace"]
    labels = ["Factor interpolation", "Effective update", "SVD subspace"]
    by_operator: dict[str, list[float]] = {name: [] for name in names}
    seed_sets = {name: set() for name in names}
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        operator = row["operator"]
        seed = _seed_value(path, row, line_number)
        if operator not in by_operator:
            raise ValueError(f"{path}:{line_number}: unknown basis operator {operator!r}")
        pair = (seed, operator)
        if pair in seen:
            raise ValueError(f"{path}:{line_number}: duplicate seed/operator pair {pair!r}")
        seen.add(pair)
        difference = _finite_value(path, row, "effective_difference", line_number)
        if difference < 0:
            raise ValueError(f"{path}:{line_number}: effective_difference cannot be negative")
        by_operator[operator].append(difference)
        seed_sets[operator].add(seed)
    expected_seeds = seed_sets[names[0]]
    if not expected_seeds or any(seed_sets[name] != expected_seeds for name in names):
        raise ValueError(f"{path}: basis operators do not share the same non-empty seed set")
    vals = [by_operator[name] for name in names]
    fig, ax = plt.subplots(figsize=(8.3, 4.6))
    bp = ax.boxplot(vals, patch_artist=True, showfliers=False,
                    medianprops={"color": "#0f172a", "linewidth": 1.4})
    ax.set_xticklabels(labels)
    for patch, c in zip(bp["boxes"], ["#fca5a5", "#93c5fd", "#86efac"]):
        patch.set_facecolor(c)
    ax.set_yscale("log")
    ax.set_ylabel("Effective offspring difference (log scale)")
    ax.set_title("Equivalent parent bases produce different factor-space offspring", loc="left", weight="bold")
    ax.grid(axis="y", which="both", color="#e2e8f0")
    fig.tight_layout()
    save_figure(fig, OUT / "basis_sensitivity.png")


def basis_condition_plot() -> None:
    path = ROOT / "paper/tables/basis_condition_results.csv"
    rows = read_csv(
        path,
        {
            "condition_number", "operator", "seeds", "mean_relative_difference",
            "ci95_low", "ci95_high", "mean_parent_factor_error",
        },
    )
    conditions = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    operators = ["factor_interpolation", "effective_interpolation", "svd_subspace"]
    labels = {
        "factor_interpolation": "Factor interpolation",
        "effective_interpolation": "Effective interpolation",
        "svd_subspace": "SVD subspace",
    }
    colors = {
        "factor_interpolation": "#b91c1c",
        "effective_interpolation": "#2563eb",
        "svd_subspace": "#0f766e",
    }
    table = {}
    seed_counts = set()
    for line_number, row in enumerate(rows, start=2):
        condition = _finite_value(path, row, "condition_number", line_number)
        operator = row["operator"]
        if condition not in conditions or operator not in operators:
            raise ValueError(f"{path}:{line_number}: unknown condition number or operator")
        key = (condition, operator)
        if key in table:
            raise ValueError(f"{path}:{line_number}: duplicate condition/operator summary")
        seed_counts.add(_seed_value(path, {"seed": row["seeds"]}, line_number))
        values = {
            field: _finite_value(path, row, field, line_number)
            for field in ("mean_relative_difference", "ci95_low", "ci95_high", "mean_parent_factor_error")
        }
        if any(value < 0 for value in values.values()):
            raise ValueError(f"{path}:{line_number}: relative differences cannot be negative")
        if not values["ci95_low"] <= values["mean_relative_difference"] <= values["ci95_high"]:
            raise ValueError(f"{path}:{line_number}: confidence interval does not bracket its mean")
        table[key] = values
    expected = {(condition, operator) for condition in conditions for operator in operators}
    if set(table) != expected or len(seed_counts) != 1:
        raise ValueError(f"{path}: summary table must contain all balanced condition/operator cells")

    fig, (upper, lower) = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    for operator in operators:
        means = np.asarray([table[(condition, operator)]["mean_relative_difference"] for condition in conditions])
        lows = np.asarray([table[(condition, operator)]["ci95_low"] for condition in conditions])
        highs = np.asarray([table[(condition, operator)]["ci95_high"] for condition in conditions])
        upper.errorbar(
            conditions,
            means,
            yerr=[means - lows, highs - means],
            marker="o",
            linewidth=1.6,
            capsize=3,
            color=colors[operator],
            label=labels[operator],
        )
    upper.set_xscale("log")
    upper.set_yscale("log")
    upper.set_ylabel("Relative offspring difference")
    upper.set_title("Crossover sensitivity to equivalent factor bases", loc="left", weight="bold")
    upper.grid(which="both", color="#e2e8f0")
    upper.legend(frameon=False, ncol=1)

    parent_errors = [
        table[(condition, operators[0])]["mean_parent_factor_error"]
        for condition in conditions
    ]
    lower.plot(conditions, parent_errors, marker="o", color="#475569", linewidth=1.6)
    lower.set_xscale("log")
    lower.set_yscale("log")
    lower.set_xticks(conditions, [f"{condition:g}" for condition in conditions])
    lower.set_xlabel("Condition number of the invertible basis transform")
    lower.set_ylabel("Parent update reconstruction error")
    lower.grid(which="both", color="#e2e8f0")
    fig.tight_layout()
    save_figure(fig, OUT / "basis_condition_sweep.png")


def operator_plot() -> None:
    path = ROOT / "experiments/results/operator_benchmark.csv"
    rows = read_csv(path, {"seed", "family", "operator", "improvement"})
    operator_order = list(dict.fromkeys(r["operator"] for r in rows))
    operators = [
        operator for operator in operator_order
        if any(r["family"] == "crossover" and r["operator"] == operator for r in rows)
    ]
    if not operators:
        raise ValueError(f"{path}: no crossover operators found")
    means, lows, highs = [], [], []
    seen = set()
    seed_sets: dict[str, set[int]] = {operator: set() for operator in operators}
    family_by_operator = {}
    values_by_operator: dict[str, list[float]] = {operator: [] for operator in operators}
    for line_number, row in enumerate(rows, start=2):
        seed = _seed_value(path, row, line_number)
        family = row["family"]
        operator = row["operator"]
        if family not in {"mutation", "crossover"} or not operator:
            raise ValueError(f"{path}:{line_number}: invalid operator family or name")
        if operator in family_by_operator and family_by_operator[operator] != family:
            raise ValueError(f"{path}:{line_number}: operator {operator!r} appears in multiple families")
        family_by_operator[operator] = family
        pair = (seed, operator)
        if pair in seen:
            raise ValueError(f"{path}:{line_number}: duplicate seed/operator pair {pair!r}")
        seen.add(pair)
        improvement = _finite_value(path, row, "improvement", line_number)
        if family == "crossover":
            seed_sets[operator].add(seed)
            values_by_operator[operator].append(improvement)
    expected_seeds = seed_sets[operators[0]]
    if not expected_seeds or any(seed_sets[operator] != expected_seeds for operator in operators):
        raise ValueError(f"{path}: crossover operators do not share the same non-empty seed set")
    for op in operators:
        x = np.asarray(values_by_operator[op])
        means.append(float(x.mean()))
        rng = np.random.default_rng(2026 + operator_order.index(op))
        boots = rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1)
        lows.append(float(np.quantile(boots, .025)))
        highs.append(float(np.quantile(boots, .975)))
    order = np.argsort(means)
    ops = [operators[i] for i in order]
    m = np.asarray(means)[order]
    lo = m - np.asarray(lows)[order]
    hi = np.asarray(highs)[order] - m
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    colors = ["#b91c1c" if x < 0 else "#0f766e" for x in m]
    y = np.arange(len(ops))
    for yi, mi, li, hii, c in zip(y, m, lo, hi, colors):
        ax.errorbar(mi, yi, xerr=[[li], [hii]], fmt="o", color=c, ecolor=c, capsize=3, markersize=5)
    ax.axvline(0, color="#475569", linewidth=0.9)
    ax.set_yticks(y, ops)
    ax.set_xlabel("Synthetic target-distance improvement")
    ax.set_title("Fixed crossover operators: 100-seed CPU diagnostic", loc="left", weight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    ax.text(.01, -.18, "Points and percentile bootstrap 95% intervals; unadjusted descriptive estimates.",
            transform=ax.transAxes, fontsize=8, color="#475569")
    fig.tight_layout()
    save_figure(fig, OUT / "operator_improvement.png")


def mutation_plot() -> None:
    path = ROOT / "experiments/results/operator_benchmark.csv"
    rows = read_csv(path, {"seed", "family", "operator", "improvement"})
    values_by_operator: dict[str, list[float]] = {}
    seed_sets: dict[str, set[int]] = {}
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        seed = _seed_value(path, row, line_number)
        if row["family"] not in {"mutation", "crossover"} or not row["operator"]:
            raise ValueError(f"{path}:{line_number}: invalid operator family or name")
        pair = (seed, row["operator"])
        if pair in seen:
            raise ValueError(f"{path}:{line_number}: duplicate seed/operator pair {pair!r}")
        seen.add(pair)
        if row["family"] == "mutation":
            operator = row["operator"]
            values_by_operator.setdefault(operator, []).append(
                _finite_value(path, row, "improvement", line_number)
            )
            seed_sets.setdefault(operator, set()).add(seed)
    if not values_by_operator:
        raise ValueError(f"{path}: no mutation operators found")
    expected_seeds = next(iter(seed_sets.values()))
    if any(seeds != expected_seeds for seeds in seed_sets.values()):
        raise ValueError(f"{path}: mutation operators do not share the same non-empty seed set")

    operators = list(values_by_operator)
    estimates = []
    for index, operator in enumerate(operators):
        sample = np.asarray(values_by_operator[operator], dtype=float)
        rng = np.random.default_rng(3026 + index)
        boots = rng.choice(sample, size=(5000, len(sample)), replace=True).mean(axis=1)
        estimates.append((operator, float(sample.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))))
    estimates.sort(key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    for y, (operator, mean, low, high) in enumerate(estimates):
        color = "#b91c1c" if mean < 0 else "#0f766e"
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", color=color,
                    ecolor=color, capsize=3, markersize=5)
    ax.axvline(0, color="#475569", linewidth=.9)
    ax.set_yticks(np.arange(len(estimates)), [item[0] for item in estimates])
    ax.set_xlabel("Synthetic target-distance improvement")
    ax.set_title("Fixed mutation operators: 100-seed CPU diagnostic", loc="left", weight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    ax.text(.01, -.18, "Points and percentile bootstrap 95% intervals; unadjusted descriptive estimates.",
            transform=ax.transAxes, fontsize=8, color="#475569")
    fig.tight_layout()
    save_figure(fig, OUT / "mutation_improvement.png")


def qwen_default_lora_costs() -> None:
    path = ROOT / "research/qwen_architecture_parameter_cost_default.csv"
    rows = read_csv(
        path,
        {
            "projection_family", "projection_name", "module_count",
            "parameters_per_rank_total", "checkpoint_config_exact", "transformers_version",
        },
    )
    family_order = ["mlp", "linear_attention", "full_attention"]
    totals = {}
    versions = set()
    exact_values = set()
    grand_total = None
    for line_number, row in enumerate(rows, start=2):
        family = row["projection_family"]
        versions.add(row["transformers_version"])
        exact_values.add(row["checkpoint_config_exact"])
        if row["projection_name"] == "TOTAL_FAMILY":
            if family not in family_order or family in totals:
                raise ValueError(f"{path}:{line_number}: unknown or duplicated family total")
            try:
                value = int(row["parameters_per_rank_total"])
                count = int(row["module_count"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: family totals must be integers") from exc
            if value < 0 or count < 1:
                raise ValueError(f"{path}:{line_number}: invalid family total")
            totals[family] = value
        elif row["projection_name"] == "TOTAL_TEXT_LINEAR_POOL":
            if grand_total is not None:
                raise ValueError(f"{path}:{line_number}: duplicate text-pool total")
            try:
                grand_total = int(row["parameters_per_rank_total"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: total must be an integer") from exc
        else:
            try:
                int(row["parameters_per_rank_total"])
                int(row["module_count"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: projection costs must be integers") from exc
    if set(totals) != set(family_order) or grand_total is None or len(versions) != 1 or exact_values != {"False"}:
        raise ValueError(f"{path}: expected all three family totals from a non-checkpoint-exact inventory")
    if grand_total != sum(totals.values()):
        raise ValueError(f"{path}: grand total does not match the family totals")

    labels = {
        "mlp": "MLP",
        "linear_attention": "Linear attention",
        "full_attention": "Full attention",
    }
    colors = {
        "mlp": "#7c3aed",
        "linear_attention": "#0f766e",
        "full_attention": "#2563eb",
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    positions = np.arange(len(family_order))
    values = np.asarray([totals[family] for family in family_order], dtype=float)
    bars = ax.barh(
        positions,
        values,
        color=[colors[family] for family in family_order],
        height=0.62,
    )
    ax.set_yticks(positions, [labels[family] for family in family_order])
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.32)
    ax.set_xlabel("Trainable adapter parameters per rank")
    ax.set_title("LoRA parameter cost by text block family", loc="left", weight="bold")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + max(values) * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{int(value):,}", va="center", fontsize=9, color="#334155")
    ax.text(
        0.01,
        -0.30,
        f"Family total: {grand_total:,} parameters per rank. Transformers {next(iter(versions))} default config; not the Qwen3.5-2B checkpoint. Vision and lm_head excluded.",
        transform=ax.transAxes,
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout()
    save_figure(fig, OUT / "qwen_default_lora_costs.png")


if __name__ == "__main__":
    workflow()
    experiment_matrix()
    basis_plot()
    basis_condition_plot()
    operator_plot()
    mutation_plot()
    qwen_default_lora_costs()
    print(f"Wrote review figures to {OUT}")
