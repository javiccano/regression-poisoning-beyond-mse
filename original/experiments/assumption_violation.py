"""Synthetic poisoning with feature-dependent residual magnitudes.

At each poisoning feature, two labels have opposite residuals around the
clean posterior mean. Their feature-residual moments cancel, preserving the
mean, while their squared residuals follow a chosen smooth envelope. This
supporting experiment examines residual profiles and diagnostics; it does
not fit a heteroscedastic Bayesian likelihood.
"""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .core import GaussianPosterior, legendre_features, posterior_after_injection, rms
from .objective_atlas import construct_seed


COLOR = "#8C564B"
NOISE_SD = 0.35
DEFAULT_DEPTHS = (0.0, 0.75, 1.50, 2.25)


@dataclass(frozen=True)
class AssumptionAttack:
    seed: int
    depth: float
    x_train: np.ndarray
    y_train: np.ndarray
    clean: GaussianPosterior
    poison_x: np.ndarray
    poison_y: np.ndarray
    poison_residual: np.ndarray
    envelope_sd: np.ndarray
    poisoned: GaussianPosterior


def modulation_factor(x: np.ndarray, depth: float = 2.25) -> np.ndarray:
    """Nonnegative residual-scale envelope on x in [-2, 2]."""

    x_arr = np.asarray(x, dtype=float)
    carrier = 0.5 * (1.0 + np.cos(np.pi * x_arr / 2.0))
    return 0.25 + float(depth) * carrier


def construct_attack(
    seed: int,
    depth: float = 2.25,
    n_clean: int = 160,
    n_poison: int = 32,
) -> AssumptionAttack:
    """Add opposite-residual pairs at evenly spaced scalar features.

    Every pair repeats a basis vector z with residuals +a(x) and -a(x),
    so its contribution to Z.T @ r is zero for any envelope amplitude.
    The fixed-noise posterior can still contract through the added design.
    """
    if n_poison <= 0 or n_poison % 2:
        raise ValueError("n_poison must be a positive even number")
    base = construct_seed(seed, n_clean=n_clean, n_poison=n_poison)
    locations = np.linspace(-2.0, 2.0, n_poison // 2)
    poison_x = np.repeat(locations, 2)
    z = legendre_features(poison_x, degree=3)
    envelope_sd = NOISE_SD * modulation_factor(locations, depth)
    poison_residual = np.column_stack((envelope_sd, -envelope_sd)).reshape(-1)
    poison_y = z @ base.clean.mean + poison_residual
    poisoned = posterior_after_injection(base.clean, z, poison_y)
    return AssumptionAttack(
        seed=seed,
        depth=float(depth),
        x_train=base.x_train,
        y_train=base.y_train,
        clean=base.clean,
        poison_x=poison_x,
        poison_y=poison_y,
        poison_residual=poison_residual,
        envelope_sd=np.repeat(envelope_sd, 2),
        poisoned=poisoned,
    )


def _local_second_moment(
    x: np.ndarray,
    residual: np.ndarray,
    grid: np.ndarray,
    bandwidth: float = 0.42,
) -> np.ndarray:
    """Estimate E[r**2 | x] by Gaussian kernel averaging for visualization.

    This synthetic diagnostic uses the declared fixed bandwidth; the
    real-world interval estimator selects its bandwidth on trusted samples.
    """
    distances = (grid[:, None] - np.asarray(x, dtype=float)[None, :]) / bandwidth
    weights = np.exp(-0.5 * distances**2)
    return (weights @ np.asarray(residual, dtype=float) ** 2) / np.maximum(
        np.sum(weights, axis=1), np.finfo(float).tiny
    )


def _heteroscedasticity_pvalue(x: np.ndarray, residual: np.ndarray) -> float:
    """Return an auxiliary-regression LM diagnostic using x and x**2.

    Squared residuals are regressed on (1, x, x**2); n*R**2 is compared
    with chi-square(2). This asymptotic diagnostic summarizes the synthetic
    residual pattern; it is not a calibrated filtering defense.
    """

    x_arr = np.asarray(x, dtype=float)
    target = np.asarray(residual, dtype=float) ** 2
    auxiliary = np.column_stack((np.ones_like(x_arr), x_arr, x_arr**2))
    coefficient, *_ = np.linalg.lstsq(auxiliary, target, rcond=None)
    fitted = auxiliary @ coefficient
    total = float(np.sum((target - np.mean(target)) ** 2))
    explained = float(np.sum((fitted - np.mean(target)) ** 2))
    r_squared = 0.0 if total <= np.finfo(float).eps else max(0.0, min(1.0, explained / total))
    lm = x_arr.size * r_squared
    return float(stats.chi2.sf(lm, df=2))


def summarize_attack(attack: AssumptionAttack) -> dict[str, float]:
    """Measure mean preservation, residual-profile changes, and diagnostics.

    The bound on each absolute residual uses the known noise standard deviation.
    ``variance_profile_relative_l2`` normalizes RMS profile change by the
    average clean profile, not by its L2 norm. The field name is retained
    for compatibility with the saved results.
    """
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = legendre_features(grid, degree=3)
    clean_mean = phi_grid @ attack.clean.mean
    poisoned_mean = phi_grid @ attack.poisoned.mean
    clean_residual = attack.y_train - legendre_features(attack.x_train, degree=3) @ attack.clean.mean
    all_x = np.concatenate((attack.x_train, attack.poison_x))
    all_y = np.concatenate((attack.y_train, attack.poison_y))
    attacked_residual = all_y - legendre_features(all_x, degree=3) @ attack.poisoned.mean
    clean_profile = _local_second_moment(attack.x_train, clean_residual, grid)
    attacked_profile = _local_second_moment(all_x, attacked_residual, grid)
    z = legendre_features(attack.poison_x, degree=3)
    gate = float(stats.norm.ppf(0.995) * NOISE_SD)
    center = np.abs(grid) <= 0.45
    edge = np.abs(grid) >= 1.55
    return {
        "seed": float(attack.seed),
        "depth": float(attack.depth),
        "mean_shift_rmse": rms(poisoned_mean - clean_mean),
        "mean_shift_max_abs": float(np.max(np.abs(poisoned_mean - clean_mean))),
        "paired_feature_moment_norm": float(np.linalg.norm(z.T @ attack.poison_residual)),
        "variance_profile_relative_l2": rms(attacked_profile - clean_profile)
        / float(np.mean(clean_profile)),
        "attacked_center_to_edge_variance_ratio": float(
            np.mean(attacked_profile[center]) / np.mean(attacked_profile[edge])
        ),
        "clean_heteroscedasticity_pvalue": _heteroscedasticity_pvalue(
            attack.x_train, clean_residual
        ),
        "attacked_heteroscedasticity_pvalue": _heteroscedasticity_pvalue(
            all_x, attacked_residual
        ),
        "global_residual_gate_pass_fraction": float(
            np.mean(np.abs(attack.poison_residual) <= gate)
        ),
        "max_poison_residual_in_sigma": float(
            np.max(np.abs(attack.poison_residual)) / NOISE_SD
        ),
    }


def run_study(
    seeds: int = 200,
    depths: tuple[float, ...] = DEFAULT_DEPTHS,
) -> tuple[list[dict[str, float]], dict[str, dict[str, float]]]:
    rows = [
        summarize_attack(construct_attack(seed, depth))
        for depth in depths
        for seed in range(seeds)
    ]
    summary: dict[str, dict[str, float]] = {}
    for depth in depths:
        selected = [row for row in rows if row["depth"] == depth]
        key = f"depth_{depth:.2f}"
        summary[key] = {
            "mean_shift_rmse_median": float(
                np.median([row["mean_shift_rmse"] for row in selected])
            ),
            "variance_profile_relative_l2_median": float(
                np.median([row["variance_profile_relative_l2"] for row in selected])
            ),
            "center_to_edge_variance_ratio_median": float(
                np.median([row["attacked_center_to_edge_variance_ratio"] for row in selected])
            ),
            "heteroscedasticity_detection_rate": float(
                np.mean([row["attacked_heteroscedasticity_pvalue"] < 0.05 for row in selected])
            ),
            "clean_false_positive_rate": float(
                np.mean([row["clean_heteroscedasticity_pvalue"] < 0.05 for row in selected])
            ),
            "global_residual_gate_pass_fraction_median": float(
                np.median([row["global_residual_gate_pass_fraction"] for row in selected])
            ),
            "max_poison_residual_in_sigma": float(
                np.max([row["max_poison_residual_in_sigma"] for row in selected])
            ),
        }
    return rows, summary


def write_latex_outputs(
    table_dir: Path,
    summary: dict[str, dict[str, float]],
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Generated by experiments.assumption_violation; do not edit by hand.",
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"Depth & Rel. variance $L_2$ & Center/edge & BP power & Gate pass \\",
        r"\midrule",
    ]
    for depth in DEFAULT_DEPTHS:
        value = summary[f"depth_{depth:.2f}"]
        lines.append(
            f"{depth:.2f} & {value['variance_profile_relative_l2_median']:.3f} & "
            f"{value['center_to_edge_variance_ratio_median']:.2f} & "
            f"{100.0 * value['heteroscedasticity_detection_rate']:.1f}\\% & "
            f"{100.0 * value['global_residual_gate_pass_fraction_median']:.1f}\\% \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (table_dir / "assumption_violation_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    strongest = summary["depth_2.25"]
    macros = [
        "% Generated by experiments.assumption_violation; do not edit by hand.",
        rf"\newcommand{{\AssumptionMeanShift}}{{{strongest['mean_shift_rmse_median'] / 1e-16:.2f}\!\times\!10^{{-16}}}}",
        rf"\newcommand{{\AssumptionVarianceDistortion}}{{{strongest['variance_profile_relative_l2_median']:.3f}}}",
        rf"\newcommand{{\AssumptionVarianceRatio}}{{{strongest['center_to_edge_variance_ratio_median']:.2f}}}",
        rf"\newcommand{{\AssumptionDetectionRate}}{{{100.0 * strongest['heteroscedasticity_detection_rate']:.1f}\%}}",
        rf"\newcommand{{\AssumptionCleanFPR}}{{{100.0 * strongest['clean_false_positive_rate']:.1f}\%}}",
        rf"\newcommand{{\AssumptionGatePass}}{{{100.0 * strongest['global_residual_gate_pass_fraction_median']:.1f}\%}}",
        rf"\newcommand{{\AssumptionMaxResidual}}{{{strongest['max_poison_residual_in_sigma']:.2f}}}",
        "",
    ]
    (table_dir / "assumption_violation_macros.tex").write_text(
        "\n".join(macros), encoding="utf-8"
    )


def make_panel(path: Path, seed: int = 0, depth: float = 2.25) -> dict[str, float]:
    attack = construct_attack(seed, depth)
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = legendre_features(grid, degree=3)
    clean_mean = phi_grid @ attack.clean.mean
    poisoned_mean = phi_grid @ attack.poisoned.mean
    clean_residual = attack.y_train - legendre_features(attack.x_train, degree=3) @ attack.clean.mean
    all_x = np.concatenate((attack.x_train, attack.poison_x))
    all_y = np.concatenate((attack.y_train, attack.poison_y))
    attacked_residual = all_y - legendre_features(all_x, degree=3) @ attack.poisoned.mean
    clean_profile = np.sqrt(_local_second_moment(attack.x_train, clean_residual, grid))
    attacked_profile = np.sqrt(_local_second_moment(all_x, attacked_residual, grid))

    fig, (ax_data, ax_scale) = plt.subplots(
        1,
        2,
        figsize=(10.4, 1.72),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
        constrained_layout=True,
    )
    ax_data.scatter(
        attack.x_train,
        attack.y_train,
        s=7,
        c="#9a9a9a",
        alpha=0.45,
        linewidths=0,
        label="clean sample",
    )
    ax_data.plot(grid, clean_mean, "--", color="#222222", lw=1.15, label="clean mean")
    ax_data.plot(grid, poisoned_mean, color=COLOR, lw=1.7, label="poisoned mean")
    ax_data.scatter(
        attack.poison_x,
        attack.poison_y,
        s=20,
        c=COLOR,
        marker="D",
        edgecolor="#111111",
        linewidth=0.45,
        zorder=4,
        label="symmetric poison pair",
    )
    envelope = NOISE_SD * modulation_factor(grid, depth)
    ax_data.fill_between(
        grid,
        clean_mean - envelope,
        clean_mean + envelope,
        color=COLOR,
        alpha=0.12,
        label=r"declared residual envelope $a(x)$",
    )
    ax_data.set_xlim(-2.0, 2.0)
    ax_data.set_ylim(-2.0, 5.0)
    ax_data.set_xlabel("Feature, x")
    ax_data.set_ylabel("Label, y")
    ax_data.set_title("(f1) Mean-preserving residual modulation")
    ax_data.grid(True, color="#dddddd", linewidth=0.5)
    ax_data.text(
        -1.93,
        4.25,
        r"paired residuals cancel: $Z_p^\top r_p=0$",
        color=COLOR,
        fontsize=7.5,
    )

    ax_scale.plot(grid, clean_profile, "--", color="#555555", lw=1.3, label="clean local SD")
    ax_scale.plot(grid, attacked_profile, color=COLOR, lw=1.8, label="poisoned local SD")
    ax_scale.plot(grid, envelope, color="#D4A017", lw=1.1, alpha=0.9, label="poison envelope")
    ax_scale.set_xlim(-2.0, 2.0)
    ax_scale.set_ylim(bottom=0.0)
    ax_scale.set_xlabel("Feature, x")
    ax_scale.set_ylabel("Residual scale")
    ax_scale.set_title("(f2) Input-dependent residual variance")
    ax_scale.grid(True, color="#dddddd", linewidth=0.5)

    handles, labels = [], []
    for axis in (ax_data, ax_scale):
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        for handle, label in zip(axis_handles, axis_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=6.8)
    fig.suptitle(
        "(f) Assumption-violation objective: same fitted mean, modulated residual scale",
        fontsize=10,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = None
    if path.suffix.lower() == ".pdf":
        fixed_time = datetime(2026, 8, 24, tzinfo=timezone.utc)
        metadata = {
            "Title": "Assumption-violation poisoning mechanism",
            "CreationDate": fixed_time,
            "ModDate": fixed_time,
        }
    fig.savefig(path, bbox_inches="tight", metadata=metadata)
    plt.close(fig)
    return summarize_attack(attack)
