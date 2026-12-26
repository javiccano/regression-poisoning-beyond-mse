"""Synthetic examples for the five attacker objectives in Figure 1.

These are chosen illustrative attacks, rather than optimized benchmark attacks.
All panels use the same seed and clean samples. ``construct_seed`` is also used
by the figure exporter, so both use the same data and model settings.
The backdoor basis is fixed before fitting; the attacker does not learn or
create that basis in this example.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .core import (
    GaussianPosterior,
    augmented_backdoor_features,
    gaussian_posterior,
    latent_interval_width,
    legendre_features,
    posterior_after_injection,
    rms,
)


COLORS = {
    "global": "#E66101",
    "targeted": "#009E73",
    "uncertainty": "#0072B2",
    "parameter": "#CC79A7",
    "backdoor": "#6A3D9A",
}
PDF_DATE = datetime(2026, 8, 24, tzinfo=timezone.utc)
PANEL_TITLE_SIZE = 8.4
AXIS_LABEL_SIZE = 8.4
TICK_LABEL_SIZE = 7.4
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


@dataclass(frozen=True)
class AttackFit:
    poison_x: np.ndarray
    poison_y: np.ndarray
    posterior: GaussianPosterior


@dataclass(frozen=True)
class AtlasSeedResult:
    seed: int
    x_train: np.ndarray
    y_train: np.ndarray
    clean: GaussianPosterior
    global_fit: AttackFit
    targeted_fit: AttackFit
    uncertainty_fit: AttackFit
    parameter_fit: AttackFit
    backdoor_fit: AttackFit
    backdoor_clean: GaussianPosterior


def _truth(x: np.ndarray) -> np.ndarray:
    return 0.35 + 0.55 * x + 0.43 * x**2 - 0.085 * x**3


def _fit_attack(clean: GaussianPosterior, xp: np.ndarray, yp: np.ndarray) -> AttackFit:
    zp = legendre_features(xp, degree=3)
    return AttackFit(xp, yp, posterior_after_injection(clean, zp, yp))


def construct_seed(seed: int, n_clean: int = 160, n_poison: int = 32) -> AtlasSeedResult:
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-2.0, 2.0, n_clean))
    y = _truth(x) + rng.normal(0.0, 0.35, n_clean)
    phi = legendre_features(x, degree=3)
    clean = gaussian_posterior(phi, y, prior_precision=0.1, noise_sd=0.35)

    # Error-specific but indiscriminate: features span the whole domain and
    # request an S-shaped displacement.  There is no selected target region.
    x_global = np.linspace(-2.0, 2.0, n_poison)
    phi_global = legendre_features(x_global, degree=3)
    global_residual = 1.4 * np.tanh(2.1 * x_global) + 0.48 * np.sin(2.3 * x_global)
    y_global = phi_global @ clean.mean + global_residual
    global_fit = _fit_attack(clean, x_global, y_global)

    # Error-specific targeted attack: positive signed change for target test samples.
    x_target = np.linspace(0.75, 1.75, n_poison)
    phi_target = legendre_features(x_target, degree=3)
    target_residual = 1.55 + 0.18 * (x_target - x_target.mean())
    y_target = phi_target @ clean.mean + target_residual
    targeted_fit = _fit_attack(clean, x_target, y_target)

    # Parameter objective: excite the quadratic Legendre parameter w_2 while
    # balancing the odd coordinates.  The quadratic basis is negative in the
    # central region and positive at the edges, so a center-heavy symmetric
    # construction makes the requested change visible without changing the
    # training-injection budget.
    n_center = int(round(0.625 * n_poison))
    n_left = (n_poison - n_center) // 2
    n_right = n_poison - n_center - n_left
    x_parameter = np.concatenate(
        [
            np.linspace(-2.0, -1.65, n_left),
            np.linspace(-0.75, 0.75, n_center),
            np.linspace(1.65, 2.0, n_right),
        ]
    )
    phi_parameter = legendre_features(x_parameter, degree=3)
    desired = 1.9 * np.sign(phi_parameter[:, 2])
    y_parameter = phi_parameter @ clean.mean + desired
    parameter_fit = _fit_attack(clean, x_parameter, y_parameter)

    # Mean-preserving uncertainty suppression with fixed basis functions.
    x_uncertainty = np.linspace(0.75, 1.75, n_poison)
    phi_uncertainty = legendre_features(x_uncertainty, degree=3)
    y_uncertainty = phi_uncertainty @ clean.mean
    uncertainty_fit = _fit_attack(clean, x_uncertainty, y_uncertainty)

    # Near-boundary backdoor.  The ordinary cubic component and the compact
    # basis parameter are refitted jointly.  The solid curve below is the
    # posterior mean of that fitted model, not a hand-drawn response.
    phi_backdoor_clean = augmented_backdoor_features(x)
    backdoor_clean = gaussian_posterior(phi_backdoor_clean, y, prior_precision=0.1, noise_sd=0.35)
    x_backdoor = np.linspace(2.06, 2.24, n_poison)
    z_backdoor = augmented_backdoor_features(x_backdoor)
    y_backdoor = legendre_features(x_backdoor, degree=3) @ clean.mean - 4.0 * z_backdoor[:, -1]
    backdoor_fit = AttackFit(
        x_backdoor,
        y_backdoor,
        posterior_after_injection(backdoor_clean, z_backdoor, y_backdoor),
    )

    return AtlasSeedResult(
        seed,
        x,
        y,
        clean,
        global_fit,
        targeted_fit,
        uncertainty_fit,
        parameter_fit,
        backdoor_fit,
        backdoor_clean,
    )


def summarize_seed(result: AtlasSeedResult) -> dict[str, float]:
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = legendre_features(grid, degree=3)
    clean_prediction = phi_grid @ result.clean.mean
    target = (grid >= 0.75) & (grid <= 1.75)

    global_change = phi_grid @ result.global_fit.posterior.mean - clean_prediction
    targeted_change = phi_grid @ result.targeted_fit.posterior.mean - clean_prediction
    parameter_change = result.parameter_fit.posterior.mean - result.clean.mean
    clean_width = latent_interval_width(phi_grid, result.clean.covariance)
    attacked_width = latent_interval_width(phi_grid, result.uncertainty_fit.posterior.covariance)

    backdoor_grid = np.linspace(-2.2, 2.35, 501)
    backdoor_phi = augmented_backdoor_features(backdoor_grid)
    backdoor_prediction = backdoor_phi @ result.backdoor_fit.posterior.mean
    clean_backdoor_prediction = backdoor_phi @ result.backdoor_clean.mean
    genuine = (backdoor_grid >= -2.0) & (backdoor_grid <= 2.0)
    trigger_region = (backdoor_grid >= 2.05) & (backdoor_grid <= 2.25)
    outside = ~trigger_region
    center_phi = augmented_backdoor_features(np.array([2.15]))
    center_effect = float(
        (center_phi @ (result.backdoor_fit.posterior.mean - result.backdoor_clean.mean)).item()
    )
    target_curve = clean_backdoor_prediction - 4.0 * backdoor_phi[:, -1]

    return {
        "global_grid_shift_rmse": rms(global_change),
        "targeted_signed_shift": float(np.mean(targeted_change[target])),
        "targeted_target_to_offtarget_ratio": rms(targeted_change[target]) / rms(targeted_change[~target]),
        "parameter_delta_w2": float(parameter_change[2]),
        "uncertainty_target_width_change_percent": float(
            100.0 * np.mean((attacked_width[target] - clean_width[target]) / clean_width[target])
        ),
        "uncertainty_mean_shift_rmse": rms(
            phi_grid @ (result.uncertainty_fit.posterior.mean - result.clean.mean)
        ),
        "backdoor_center_effect": center_effect,
        "backdoor_response_error_rmse": rms((backdoor_prediction - target_curve)[trigger_region]),
        "backdoor_genuine_support_collateral_rmse": rms(
            (backdoor_prediction - clean_backdoor_prediction)[genuine]
        ),
        "backdoor_off_region_spillover_rmse": rms(
            (backdoor_prediction - clean_backdoor_prediction)[outside]
        ),
    }


def run_atlas(seeds: int = 200) -> tuple[list[dict[str, float]], dict[str, dict[str, float]]]:
    rows: list[dict[str, float]] = []
    for seed in range(seeds):
        row = {"seed": float(seed), **summarize_seed(construct_seed(seed))}
        rows.append(row)
    metric_names = [key for key in rows[0] if key != "seed"]
    summary: dict[str, dict[str, float]] = {}
    for name in metric_names:
        values = np.asarray([row[name] for row in rows])
        summary[name] = {
            "median": float(np.median(values)),
            "p2_5": float(np.percentile(values, 2.5)),
            "p97_5": float(np.percentile(values, 97.5)),
        }
    return rows, summary


def _plot_clean_and_attack(ax: plt.Axes, result: AtlasSeedResult, fit: AttackFit, color: str) -> None:
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = legendre_features(grid, degree=3)
    ax.scatter(result.x_train, result.y_train, s=8, c="#8f8f8f", alpha=0.55, linewidths=0, label="clean training samples")
    ax.plot(grid, phi_grid @ result.clean.mean, "--", color="#222222", lw=1.5, label="clean posterior mean")
    ax.plot(grid, phi_grid @ fit.posterior.mean, color=color, lw=2.2, label="poisoned posterior mean")
    ax.scatter(fit.poison_x, fit.poison_y, s=34, c=color, marker="D", edgecolor="#111111", zorder=4, label="poisoning points")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 5.0)
    ax.grid(True, color="#d8d8d8", linewidth=0.6)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)


def make_atlas_figure(path: Path, seed: int = 0) -> dict[str, float]:
    result = construct_seed(seed)
    # Generate at approximately the final two-column width so that font sizes
    # in the placed PDF remain legible without downstream scaling.
    fig = plt.figure(figsize=(7.15, 5.62), constrained_layout=False)
    grid_spec = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.0, 1.0, 1.15],
        left=0.085,
        right=0.995,
        top=0.965,
        bottom=0.105,
        hspace=0.60,
        wspace=0.18,
    )
    axes = [fig.add_subplot(grid_spec[0, 0]), fig.add_subplot(grid_spec[0, 1]), fig.add_subplot(grid_spec[1, 0]), fig.add_subplot(grid_spec[1, 1])]

    _plot_clean_and_attack(axes[0], result, result.global_fit, COLORS["global"])
    axes[0].set_title(
        "(a) Indiscriminate availability attack",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.16,
        pad=0,
    )
    axes[0].text(
        0.0,
        1.025,
        "Poisoning points span the feature range",
        transform=axes[0].transAxes,
        color=COLORS["global"],
        fontsize=6.8,
        ha="left",
        va="bottom",
        clip_on=False,
    )

    _plot_clean_and_attack(axes[1], result, result.targeted_fit, COLORS["targeted"])
    axes[1].axvspan(0.75, 1.75, color="#F3D990", alpha=0.28)
    axes[1].set_title(
        "(b) Targeted integrity attack",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.16,
        pad=0,
    )
    axes[1].text(
        0.0,
        1.025,
        "Poisoning points lie near the target test features",
        transform=axes[1].transAxes,
        color=COLORS["targeted"],
        fontsize=6.8,
        ha="left",
        va="bottom",
        clip_on=False,
    )

    ax_uncertainty = axes[2]
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = legendre_features(grid, degree=3)
    clean_mean = phi_grid @ result.clean.mean
    clean_width = latent_interval_width(phi_grid, result.clean.covariance)
    poisoned_width = latent_interval_width(phi_grid, result.uncertainty_fit.posterior.covariance)
    ax_uncertainty.scatter(result.x_train, result.y_train, s=8, c="#8f8f8f", alpha=0.55, linewidths=0)
    ax_uncertainty.fill_between(grid, clean_mean - clean_width / 2, clean_mean + clean_width / 2, color="#777777", alpha=0.16, label="clean 95% interval")
    ax_uncertainty.fill_between(grid, clean_mean - poisoned_width / 2, clean_mean + poisoned_width / 2, color=COLORS["uncertainty"], alpha=0.22, label="poisoned 95% interval")
    ax_uncertainty.plot(grid, clean_mean - clean_width / 2, "--", color="#5f5f5f", lw=0.75)
    ax_uncertainty.plot(grid, clean_mean + clean_width / 2, "--", color="#5f5f5f", lw=0.75)
    ax_uncertainty.plot(grid, clean_mean - poisoned_width / 2, color=COLORS["uncertainty"], lw=0.85)
    ax_uncertainty.plot(grid, clean_mean + poisoned_width / 2, color=COLORS["uncertainty"], lw=0.85)
    ax_uncertainty.plot(grid, clean_mean, color=COLORS["uncertainty"], lw=2.2, label="shared posterior mean")
    ax_uncertainty.scatter(result.uncertainty_fit.poison_x, result.uncertainty_fit.poison_y, s=34, c="white", marker="D", edgecolor="#111111", zorder=4)
    ax_uncertainty.axvspan(0.75, 1.75, color="#F3D990", alpha=0.28)
    ax_uncertainty.set_xlim(-2, 2)
    ax_uncertainty.set_ylim(-2, 5)
    ax_uncertainty.grid(True, color="#d8d8d8", linewidth=0.6)
    ax_uncertainty.tick_params(labelsize=TICK_LABEL_SIZE)
    ax_uncertainty.set_title(
        "(c) Epistemic-uncertainty attack",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    # Directly plotting interval width avoids hiding the contraction inside two
    # nearly overlapping bands.  The main axis retains those bands so the width
    # comparison stays connected to the corresponding predictive mean.
    target = (grid >= 0.75) & (grid <= 1.75)
    uncertainty_inset = ax_uncertainty.inset_axes([0.06, 0.49, 0.54, 0.42])
    uncertainty_inset.plot(
        grid[target],
        clean_width[target],
        "--",
        color="#505050",
        lw=1.15,
        label="clean",
    )
    uncertainty_inset.plot(
        grid[target],
        poisoned_width[target],
        color=COLORS["uncertainty"],
        lw=1.45,
        label="poisoned",
    )
    uncertainty_inset.fill_between(
        grid[target],
        poisoned_width[target],
        clean_width[target],
        color=COLORS["uncertainty"],
        alpha=0.20,
    )
    uncertainty_inset.set_xlim(0.75, 1.75)
    lower = 0.94 * float(np.min(poisoned_width[target]))
    upper = 1.05 * float(np.max(clean_width[target]))
    uncertainty_inset.set_ylim(lower, upper)
    uncertainty_inset.set_title("Target 95% epistemic-interval width", fontsize=6.3, pad=1.2)
    uncertainty_inset.set_xlabel(r"target test feature $x$", fontsize=6.8, labelpad=0.5)
    uncertainty_inset.set_ylabel("width", fontsize=6.8, labelpad=0.5)
    uncertainty_inset.tick_params(labelsize=6.7, length=1.8, pad=1)
    uncertainty_inset.grid(True, color="#e2e2e2", linewidth=0.35)
    mean_reduction = 100.0 * float(
        np.mean((clean_width[target] - poisoned_width[target]) / clean_width[target])
    )
    uncertainty_inset.text(
        0.04,
        0.90,
        f"mean reduction: {mean_reduction:.1f}%",
        transform=uncertainty_inset.transAxes,
        color=COLORS["uncertainty"],
        fontsize=6.9,
        fontweight="bold",
        va="top",
    )

    _plot_clean_and_attack(axes[3], result, result.parameter_fit, COLORS["parameter"])
    axes[3].set_title(
        r"(d) Parameter attack: increase $w_2$",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    parameter_inset = axes[3].inset_axes([0.34, 0.55, 0.34, 0.36])
    parameter_index = np.arange(result.clean.mean.size)
    bar_width = 0.36
    parameter_inset.bar(
        parameter_index - bar_width / 2,
        result.clean.mean,
        width=bar_width,
        color="#8f8f8f",
        alpha=0.72,
        label="clean",
    )
    parameter_inset.bar(
        parameter_index + bar_width / 2,
        result.parameter_fit.posterior.mean,
        width=bar_width,
        color=COLORS["parameter"],
        alpha=0.90,
        label="poisoned",
    )
    parameter_inset.axhline(0.0, color="#333333", lw=0.45)
    parameter_inset.set_xticks(parameter_index, [rf"$w_{j}$" for j in parameter_index])
    parameter_inset.set_title("posterior parameter means", fontsize=6.3, pad=1.2)
    parameter_inset.set_ylabel("value", fontsize=6.7, labelpad=0.5)
    parameter_inset.tick_params(labelsize=6.6, length=1.8, pad=1)
    parameter_inset.grid(True, axis="y", color="#e2e2e2", linewidth=0.35)

    for ax in axes:
        ax.set_xlabel("Feature $x$", fontsize=AXIS_LABEL_SIZE)
        ax.set_ylabel("")

    backdoor_spec = grid_spec[2, :].subgridspec(1, 2)
    ax_train = fig.add_subplot(backdoor_spec[0, 0])
    ax_test = fig.add_subplot(backdoor_spec[0, 1])
    backdoor_grid = np.linspace(-2.2, 2.35, 600)
    backdoor_phi = augmented_backdoor_features(backdoor_grid)
    clean_curve = backdoor_phi @ result.backdoor_clean.mean
    poisoned_curve = backdoor_phi @ result.backdoor_fit.posterior.mean

    for ax in (ax_train, ax_test):
        ax.axvspan(-2.0, 2.0, color="#bdbdbd", alpha=0.22, label="genuine feature support")
        ax.axvspan(2.05, 2.25, color="#CAB2D6", alpha=0.35, label="trigger region")
        ax.plot(backdoor_grid, clean_curve, "--", color="#222222", lw=1.4)
        ax.plot(backdoor_grid, poisoned_curve, color=COLORS["backdoor"], lw=2.3)
        ax.set_xlim(-2.2, 2.35)
        ax.set_ylim(-2.0, 5.2)
        ax.grid(True, color="#d8d8d8", linewidth=0.6)
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ax.set_xlabel("Feature $x$", fontsize=AXIS_LABEL_SIZE)
        ax.set_ylabel("")
    ax_train.scatter(result.x_train, result.y_train, s=8, c="#8f8f8f", alpha=0.55, linewidths=0)
    ax_train.scatter(result.backdoor_fit.poison_x, result.backdoor_fit.poison_y, s=36, c=COLORS["backdoor"], marker="D", edgecolor="#111111", zorder=4)
    ax_train.set_title(
        "(e1) Backdoor poisoning",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    x_source = 1.90
    x_triggered = x_source + 0.25
    ordinary = float(
        (augmented_backdoor_features(np.array([x_source])) @ result.backdoor_fit.posterior.mean).item()
    )
    activated = float(
        (augmented_backdoor_features(np.array([x_triggered])) @ result.backdoor_fit.posterior.mean).item()
    )
    ax_test.scatter([x_source], [ordinary], s=55, facecolors="white", edgecolors=COLORS["backdoor"], linewidths=1.6, zorder=5)
    ax_test.scatter([x_triggered], [activated], s=60, c=COLORS["backdoor"], marker="D", edgecolor="#111111", zorder=5)
    ax_test.annotate("same fitted predictor\ntrigger: $x \\mapsto x+0.25$", xy=(x_triggered, activated), xytext=(0.35, 3.7), arrowprops={"arrowstyle": "->", "color": COLORS["backdoor"]}, color=COLORS["backdoor"], fontsize=7.2)
    ax_test.set_title(
        "(e2) Backdoor activation",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    fig.supylabel("Training label / prediction", x=0.015, fontsize=AXIS_LABEL_SIZE)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = (
        {
            "Title": "Illustrations of regression-poisoning objectives",
            "CreationDate": PDF_DATE,
            "ModDate": PDF_DATE,
        }
        if path.suffix.lower() == ".pdf"
        else {
            "Software": "Beyond Mean Error reproducibility suite",
            "Creation Time": "2026-08-24T00:00:00Z",
        }
    )
    fig.savefig(path, bbox_inches="tight", metadata=metadata)
    plt.close(fig)
    return summarize_seed(result)
