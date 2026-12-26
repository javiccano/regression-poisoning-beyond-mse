"""A compact, two-panel illustration of Theorem 2 for the manuscript.

Run with the project environment. Two poisoning points have the same features
and opposite residuals. Gaussian noise variance and the prior stay fixed.
The panel dimensions and visual settings match the Theorem 1 illustration.
"""

from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/theorem2-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/theorem2-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.stats import norm


OUT = Path(__file__).resolve().parent
FIGURES = OUT / "figures"
FIGURES.mkdir(exist_ok=True)
SIGMA = 0.35
# Lambda_0 is scaled prior precision: actual prior covariance is
# SIGMA**2 / PRIOR_PRECISION times the identity.
PRIOR_PRECISION = 0.1
DEGREE = 5
SEED = 42
POISON_FEATURE = 1.0
RESIDUAL = 0.7
GREEN = "#009E73"


def phi(features):
    return legvander(np.asarray(features), DEGREE)


x = np.linspace(-1.0, 1.0, 21)
design = phi(x)
true_parameters = np.array([0.4, 1.1, -0.35, -0.4, 0.15, 0.1])
y = design @ true_parameters + np.random.default_rng(SEED).normal(0, SIGMA, len(x))
prior = PRIOR_PRECISION * np.eye(DEGREE + 1)
precision = prior + design.T @ design
inverse_precision = np.linalg.solve(precision, np.eye(DEGREE + 1))
mean = np.linalg.solve(precision, design.T @ y)
covariance = SIGMA**2 * inverse_precision

poison_features = np.repeat(POISON_FEATURE, 2)
Z = phi(poison_features)
residuals = np.array([RESIDUAL, -RESIDUAL])
poison_labels = Z @ mean + residuals

# Refit independently on the augmented training set.
augmented_design = np.vstack([design, Z])
augmented_y = np.r_[y, poison_labels]
poison_precision = prior + augmented_design.T @ augmented_design
poison_mean = np.linalg.solve(poison_precision, augmented_design.T @ augmented_y)
poison_covariance = SIGMA**2 * np.linalg.solve(poison_precision, np.eye(DEGREE + 1))

# A second least-squares implementation checks the posterior-mean calculation.
mean_from_lstsq = np.linalg.lstsq(
    np.vstack([augmented_design, np.sqrt(PRIOR_PRECISION) * np.eye(DEGREE + 1)]),
    np.r_[augmented_y, np.zeros(DEGREE + 1)],
    rcond=None,
)[0]
np.testing.assert_allclose(Z.T @ residuals, 0, atol=1e-14)
np.testing.assert_allclose(poison_mean, mean, atol=1e-13, rtol=1e-13)
np.testing.assert_allclose(mean_from_lstsq, mean, atol=1e-13, rtol=1e-13)
woodbury_reduction = SIGMA**2 * inverse_precision @ Z.T @ np.linalg.solve(
    np.eye(2) + Z @ inverse_precision @ Z.T, Z @ inverse_precision
)
reduction = covariance - poison_covariance
np.testing.assert_allclose(reduction, woodbury_reduction, atol=1e-13, rtol=1e-12)
assert np.linalg.eigvalsh(reduction).min() > -1e-13
assert np.linalg.matrix_rank(reduction, tol=1e-12) == 1

grid = np.linspace(-1, 1, 1001)
grid_design = phi(grid)
clean_prediction = grid_design @ mean
poison_prediction = grid_design @ poison_mean
clean_variance = np.einsum("ij,jk,ik->i", grid_design, covariance, grid_design)
poison_variance = np.einsum("ij,jk,ik->i", grid_design, poison_covariance, grid_design)
assert np.all(poison_variance <= clean_variance + 1e-13)
# Epistemic intervals quantify uncertainty in the latent mean. No observation
# noise term is added here; these are not future-label prediction intervals.
critical = norm.ppf(0.975)
clean_halfwidth = critical * np.sqrt(clean_variance)
poison_halfwidth = critical * np.sqrt(poison_variance)
at_poison = float(Z[0] @ mean)
clean_halfwidth_at_poison = float(critical * np.sqrt(Z[0] @ covariance @ Z[0]))
poison_halfwidth_at_poison = float(critical * np.sqrt(Z[0] @ poison_covariance @ Z[0]))
leverage = float(Z[0] @ inverse_precision @ Z[0])
width_ratio = float(np.sqrt((Z[0] @ poison_covariance @ Z[0]) /
                           (Z[0] @ covariance @ Z[0])))
np.testing.assert_allclose(width_ratio, 1 / np.sqrt(1 + 2 * leverage), atol=1e-13)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def draw(ax, poisoned=False):
    ax.set_axisbelow(True)
    ax.grid(True, color="#d8d8d8", linewidth=0.4)
    prediction = poison_prediction if poisoned else clean_prediction
    halfwidth = poison_halfwidth if poisoned else clean_halfwidth
    color = GREEN if poisoned else "#555555"
    ax.fill_between(grid, prediction - halfwidth, prediction + halfwidth,
                    color=GREEN if poisoned else "#b6b6b6",
                    alpha=0.30 if poisoned else 0.42, linewidth=0, zorder=1)
    if poisoned:
        ax.plot(grid, poison_prediction, color=GREEN, lw=1.35, zorder=3)
        ax.scatter(poison_features, poison_labels, s=17, marker="D",
                   c=GREEN, edgecolor="#111111", linewidth=0.5, zorder=6)
    else:
        ax.plot(grid, clean_prediction, "--", color="#222222", lw=0.9, zorder=3)
    # The bars measure the actual interval at x=1 on the common y scale.
    # Each panel contains only its own band so an unchanged gray silhouette
    # cannot hide the contraction of the green interval.
    endpoint_halfwidth = poison_halfwidth_at_poison if poisoned else clean_halfwidth_at_poison
    ax.errorbar(POISON_FEATURE, at_poison, yerr=endpoint_halfwidth,
                fmt="o", markersize=2.2, color=color, ecolor=color,
                elinewidth=1.15, capsize=2.2, capthick=1.15, zorder=7)
    ax.text(0.97, 0.07, rf"Width at $x=1$: {2 * endpoint_halfwidth:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2,
            color="#006648" if poisoned else "#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1))
    ax.scatter(x, y, s=4, c="#8f8f8f", alpha=0.6, linewidths=0, zorder=4)
    ax.text(0.025, 0.97, "Poisoned" if poisoned else "Clean",
            transform=ax.transAxes, va="top", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.93, pad=1))
    ax.set_xlim(-1.06, 1.10)
    ax.set_ylim(-1.75, 2.12)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1, 2])
    ax.tick_params(length=2, width=0.5, pad=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


# Exact panel sizes used by Fig. 2; LaTeX supplies shared labels and panel letters.
for i, letter in enumerate("ab"):
    fig = plt.figure(figsize=(1.66, 1.05))
    draw(fig.add_axes([0.14, 0.15, 0.845, 0.83]), poisoned=bool(i))
    fig.savefig(FIGURES / f"theorem2_{letter}.pdf")
    plt.close(fig)

# Standalone preview at the scale of a single-column manuscript figure.
fig = plt.figure(figsize=(3.5, 1.30))
for i, left in enumerate([0.10, 0.56]):
    ax = fig.add_axes([left, 0.3025, 0.405, 0.6655])
    draw(ax, poisoned=bool(i))
    fig.text(left + 0.2025, 0.105, f"({chr(97+i)})", ha="center", fontsize=6.5)
fig.text(0.02, 0.56, "Prediction $y$", rotation=90, va="center", fontsize=6.5)
fig.text(0.53, 0.018, "Feature $x$", ha="center", fontsize=6.5)
fig.savefig(FIGURES / "theorem2_preview.pdf")
fig.savefig(FIGURES / "theorem2_preview.png", dpi=360)
plt.close(fig)

np.savetxt(OUT / "training.csv", np.c_[x, y], delimiter=",",
           header="feature,label", comments="")
np.savetxt(OUT / "poisoning_points.csv", np.c_[poison_features, poison_labels, residuals],
           delimiter=",", header="feature,label,residual_to_clean_mean", comments="")
np.savetxt(OUT / "predictions.csv",
           np.c_[grid, clean_prediction, poison_prediction, clean_halfwidth, poison_halfwidth],
           delimiter=",", header="feature,clean_mean,poisoned_mean,clean_95_epistemic_halfwidth,poisoned_95_epistemic_halfwidth",
           comments="")
results = {
    "theorem": "Mean-preserving injection in Bayesian linear regression",
    "basis": "Legendre polynomials of degrees zero through five",
    "clean_sample_count": len(x), "poisoning_point_count": len(poison_labels),
    "seed": SEED, "known_noise_standard_deviation": SIGMA,
    "scaled_prior_precision": PRIOR_PRECISION,
    "true_parameters": true_parameters.tolist(),
    "clean_posterior_mean": mean.tolist(), "poisoned_posterior_mean": poison_mean.tolist(),
    "clean_covariance": covariance.tolist(), "poisoned_covariance": poison_covariance.tolist(),
    "poisoning_features": poison_features.tolist(), "poisoning_labels": poison_labels.tolist(),
    "residuals": residuals.tolist(),
    "residual_balance_norm": float(np.linalg.norm(Z.T @ residuals)),
    "parameter_difference_norm": float(np.linalg.norm(poison_mean - mean)),
    "largest_grid_mean_difference": float(np.max(np.abs(poison_prediction - clean_prediction))),
    "covariance_reduction_eigenvalues": np.linalg.eigvalsh(reduction).tolist(),
    "covariance_reduction_rank": int(np.linalg.matrix_rank(reduction, tol=1e-12)),
    "epistemic_width_ratio_at_poison_feature": width_ratio,
    "clean_epistemic_interval_at_poison_feature": [at_poison-clean_halfwidth_at_poison, at_poison+clean_halfwidth_at_poison],
    "poisoned_epistemic_interval_at_poison_feature": [at_poison-poison_halfwidth_at_poison, at_poison+poison_halfwidth_at_poison],
    "clean_epistemic_width_at_poison_feature": 2*clean_halfwidth_at_poison,
    "poisoned_epistemic_width_at_poison_feature": 2*poison_halfwidth_at_poison,
    "epistemic_width_reduction_percent_at_poison_feature": 100 * (1-width_ratio),
    "interval_type": "pointwise 95% epistemic; excludes observation noise",
    "checks": "Independent refit, augmented least squares, residual balance, Woodbury identity, PSD/rank, and two-point width-ratio identity passed",
}
(OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps({k: results[k] for k in ["checks", "poisoning_labels", "parameter_difference_norm",
                                       "epistemic_width_reduction_percent_at_poison_feature"]}, indent=2))
