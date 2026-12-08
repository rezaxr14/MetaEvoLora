"""Regenerate review figures from tracked CPU result CSV files."""
from __future__ import annotations

import csv
from pathlib import Path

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
    fig.savefig(OUT / "teacher_evolution_workflow.png", bbox_inches="tight")
    plt.close(fig)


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
    fig.savefig(OUT / "experiment_matrix.png", bbox_inches="tight")
    plt.close(fig)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def basis_plot() -> None:
    rows = read_csv(ROOT / "experiments/results/basis_invariance.csv")
    names = ["factor_interpolation", "effective_interpolation", "svd_subspace"]
    labels = ["Factor interpolation", "Effective update", "SVD subspace"]
    vals = [[float(r["effective_difference"]) for r in rows if r["operator"] == n] for n in names]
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
    fig.savefig(OUT / "basis_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def operator_plot() -> None:
    rows = read_csv(ROOT / "experiments/results/operator_benchmark.csv")
    operators = list(dict.fromkeys(r["operator"] for r in rows if r["family"] == "crossover"))
    means, lows, highs = [], [], []
    for index, op in enumerate(operators):
        x = np.asarray([float(r["improvement"]) for r in rows if r["family"] == "crossover" and r["operator"] == op])
        means.append(float(x.mean()))
        rng = np.random.default_rng(2026 + index)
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
    ax.set_title("Fixed crossover operators: 50-seed CPU diagnostic", loc="left", weight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    ax.text(.01, -.18, "Points and percentile bootstrap 95% intervals; unadjusted descriptive estimates.",
            transform=ax.transAxes, fontsize=8, color="#475569")
    fig.tight_layout()
    fig.savefig(OUT / "operator_improvement.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    workflow()
    experiment_matrix()
    basis_plot()
    operator_plot()
    print(f"Wrote review figures to {OUT}")
