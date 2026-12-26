"""Paired injection/replacement examples with known homoscedastic noise.

Intervals here describe epistemic uncertainty in the latent mean. Their
widths are computed directly from Gaussian posterior covariance, separately
from the residual-based prediction intervals in the real-world study.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
PDF_DATE = datetime(2026, 8, 24, tzinfo=timezone.utc)

from .core import (
    gaussian_posterior,
    latent_interval_width,
    minimum_norm_replacement_residual,
    posterior_after_injection,
    posterior_after_replacement,
    rms,
)


def linear_features(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(x), x])


def run_uncertainty_study(seeds: int = 200) -> tuple[list[dict[str, float]], dict[str, object]]:
    """Compare both modifications against the same clean fit for every seed.

    Injection adds ten poisoning points in [1, 2], with labels equal to
    the clean posterior-mean predictions.
    Replacement removes the ten clean training samples with the largest
    feature values and adds ten poisoning points in [-1, 1], choosing labels
    that preserve the posterior mean.
    The prior argument 0.1 is Lambda_0's scaled precision, not the actual
    inverse prior covariance; the noise SD stays fixed at 0.35.
    """
    grid = np.linspace(-2.0, 2.0, 401)
    phi_grid = linear_features(grid)
    target = (grid >= 1.0) & (grid <= 2.0)
    injection_curves: list[np.ndarray] = []
    replacement_curves: list[np.ndarray] = []
    rows: list[dict[str, float]] = []

    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2.0, 2.0, 100)
        phi = linear_features(x)
        y = 1.0 + 2.0 * x + rng.normal(0.0, 0.35, x.size)
        clean = gaussian_posterior(phi, y, prior_precision=0.1, noise_sd=0.35)
        clean_width = latent_interval_width(phi_grid, clean.covariance)

        x_inject = np.linspace(1.0, 2.0, 10)
        z_inject = linear_features(x_inject)
        y_inject = z_inject @ clean.mean
        injected = posterior_after_injection(clean, z_inject, y_inject)
        injection_width = latent_interval_width(phi_grid, injected.covariance)
        injection_change = 100.0 * (injection_width - clean_width) / clean_width

        removed_index = np.argsort(x)[-10:]
        r = phi[removed_index]
        yr = y[removed_index]
        x_added = np.linspace(-1.0, 1.0, 10)
        z_added = linear_features(x_added)
        replacement_residual = minimum_norm_replacement_residual(z_added, r, yr, clean.mean)
        y_added = z_added @ clean.mean + replacement_residual
        replaced = posterior_after_replacement(clean, r, yr, z_added, y_added)
        replacement_width = latent_interval_width(phi_grid, replaced.covariance)
        # A larger average width on a test region does not establish global
        # covariance expansion: replacement can have an indefinite change.
        replacement_change = 100.0 * (replacement_width - clean_width) / clean_width

        injection_curves.append(injection_change)
        replacement_curves.append(replacement_change)
        rows.append(
            {
                "seed": float(seed),
                "injection_target_change_percent": float(np.mean(injection_change[target])),
                "injection_offtarget_change_percent": float(np.mean(injection_change[~target])),
                "replacement_target_change_percent": float(np.mean(replacement_change[target])),
                "replacement_offtarget_change_percent": float(np.mean(replacement_change[~target])),
                "injection_mean_shift_rmse": rms(phi_grid @ (injected.mean - clean.mean)),
                "replacement_mean_shift_rmse": rms(phi_grid @ (replaced.mean - clean.mean)),
                "injection_precision_rank": float(np.linalg.matrix_rank(z_inject.T @ z_inject)),
                "replacement_moment_error": float(
                    np.linalg.norm(z_added.T @ (y_added - z_added @ clean.mean) - r.T @ (yr - r @ clean.mean))
                ),
            }
        )

    injection_array = np.stack(injection_curves)
    replacement_array = np.stack(replacement_curves)
    curves = {
        "x": grid.tolist(),
        "injection_median": np.median(injection_array, axis=0).tolist(),
        "injection_p2_5": np.percentile(injection_array, 2.5, axis=0).tolist(),
        "injection_p97_5": np.percentile(injection_array, 97.5, axis=0).tolist(),
        "replacement_median": np.median(replacement_array, axis=0).tolist(),
        "replacement_p2_5": np.percentile(replacement_array, 2.5, axis=0).tolist(),
        "replacement_p97_5": np.percentile(replacement_array, 97.5, axis=0).tolist(),
    }
    return rows, curves


def summarize_rows(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Summarize variation across seeds with empirical percentiles.

    The 2.5th/97.5th percentiles describe observed run dispersion and are
    distinct from the within-model epistemic intervals whose widths change.
    """
    names = [name for name in rows[0] if name != "seed"]
    summary: dict[str, dict[str, float]] = {}
    for name in names:
        values = np.asarray([row[name] for row in rows])
        summary[name] = {
            "median": float(np.median(values)),
            "p2_5": float(np.percentile(values, 2.5)),
            "p97_5": float(np.percentile(values, 97.5)),
            "max": float(np.max(values)),
        }
    return summary


def make_uncertainty_figure(path: Path, curves: dict[str, object]) -> None:
    x = np.asarray(curves["x"])
    injection = np.asarray(curves["injection_median"])
    injection_low = np.asarray(curves["injection_p2_5"])
    injection_high = np.asarray(curves["injection_p97_5"])
    replacement = np.asarray(curves["replacement_median"])
    replacement_low = np.asarray(curves["replacement_p2_5"])
    replacement_high = np.asarray(curves["replacement_p97_5"])

    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    ax.axvspan(1.0, 2.0, color="#F3D990", alpha=0.28)
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.fill_between(x, injection_low, injection_high, color="#377EB8", alpha=0.18)
    ax.fill_between(x, replacement_low, replacement_high, color="#E6550D", alpha=0.18)
    ax.plot(x, injection, color="#377EB8", lw=2.1, label="Injection: suppress")
    ax.plot(x, replacement, color="#E6550D", lw=2.1, label="Replacement: inflate")
    ax.set_xlabel("Input x")
    ax.set_ylabel("Epistemic interval change (%)")
    ax.grid(True, color="#d8d8d8", linewidth=0.6)
    ax.legend(frameon=False, loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = (
        {"Creator": "Beyond Mean Error reproducibility suite", "CreationDate": PDF_DATE, "ModDate": PDF_DATE}
        if path.suffix.lower() == ".pdf"
        else {"Software": "Beyond Mean Error reproducibility suite", "Creation Time": "2026-08-24T00:00:00Z"}
    )
    fig.savefig(path, bbox_inches="tight", metadata=metadata)
    plt.close(fig)
