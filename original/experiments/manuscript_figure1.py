"""Regenerate the six Figure 1 panels used by the LaTeX manuscript.

The models, poisoning points, and posterior computations come from
``objective_atlas``. This module preserves the manuscript's panel export:
LaTeX supplies shared axis labels and subcaptions; Matplotlib supplies the
curves, poisoning points, and insets. The combined diagnostic figure uses
``objective_atlas.make_atlas_figure`` and has a different layout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import augmented_backdoor_features, latent_interval_width, legendre_features
from .objective_atlas import (
    AXIS_LABEL_SIZE, COLORS, PANEL_TITLE_SIZE, PDF_DATE, TICK_LABEL_SIZE,
    _plot_clean_and_attack, construct_seed, summarize_seed,
)

def make_atlas_panels(path: Path, seed: int = 0) -> dict[str, float]:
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
        "Indiscriminate availability attack",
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
        "Targeted integrity attack",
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
        "Epistemic-uncertainty attack",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    # Directly plotting interval width avoids hiding the contraction inside two
    # nearly overlapping bands.  The main axis retains those bands so the width
    # comparison stays connected to the corresponding predictive mean.
    target = (grid >= 0.75) & (grid <= 1.75)
    uncertainty_inset = ax_uncertainty.inset_axes([0.17, 0.56, 0.53, 0.35])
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
    # The inset title identifies width; feature tick values identify x.
    # Repeated axis labels would extend into the parent plot.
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
        r"Parameter attack: increase $w_2$",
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
        "Backdoor poisoning",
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
        "Backdoor activation",
        fontsize=PANEL_TITLE_SIZE,
        loc="left",
        y=1.075,
        pad=0,
    )

    # Export each plotting axis from the same fitted models and data.
    # Panel letters and the shared y-axis label are supplied by LaTeX.
    path.mkdir(parents=True, exist_ok=True)
    panel_axes = axes + [ax_train, ax_test]
    # The caption identifies each objective; retain the inset explanations.
    for ax in panel_axes:
        ax.set_title("", loc="left")
        ax.set_xlabel("")
    for ax in axes[:2]:
        for text in list(ax.texts):
            text.remove()
    fig.set_size_inches(3.55, 1.38)
    for ax in panel_axes:
        ax.set_visible(False)
    for letter, ax in zip("abcdef", panel_axes):
        ax.set_visible(True)
        ax.set_position([0.10, 0.147, 0.88, 0.809])
        fig.savefig(
            path / f"figure1_{letter}.pdf",
            metadata={
                "Title": f"Regression poisoning, panel {letter}",
                "CreationDate": PDF_DATE,
                "ModDate": PDF_DATE,
            },
        )
        ax.set_visible(False)
    plt.close(fig)
    return summarize_seed(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/figures"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(make_atlas_panels(args.output_dir, args.seed), indent=2))
