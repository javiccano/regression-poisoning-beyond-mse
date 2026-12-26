"""Ridge-preserving poisoning and residual-based prediction intervals.

The defender fits ridge on training samples, selects a residual-scale
estimator on trusted tuning samples, and sets interval multipliers and
thresholds on separate trusted calibration samples. The attacker sees
training and tuning samples and copies tuning features into poisoning
points; it has no access to calibration or test samples during attack design.

Poisoning residuals lie in ker([1, X_poison].T), preserving both fitted
parameters and intercept while altering squared training residuals. The
interval pipeline reuses those residuals after refitting and recalibration.
The reported residual tests are diagnostics; they never remove samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg, stats

from .regression_utils import PUBLIC_RUN_COUNT, Split, fit_ridge, make_split
from .real_world_datasets import load_dataset
from .residual_scale import (BANDWIDTH_GRID, ScaleChoice, rank_coordinate,
                             residual_scale, select_scale, trusted_partitions)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


PDF_DATE = datetime(2026, 8, 24, tzinfo=timezone.utc)
DEFAULT_BUDGET = 0.05
DIAGNOSTIC_QUANTILE = 0.99
INTERVAL_COVERAGE = 0.90
ABSTENTION_QUANTILE = 0.80
BATCH_CALIBRATION_DRAWS = 500
BATCH_EVALUATION_DRAWS = 200
VALIDATION_SCALE_REFERENCE = "validation_q99"
CONSERVATIVE_SCALE_REFERENCE = "min_training_validation_q99"
DATASET_KEYS = ("california", "concrete", "appliances", "seoul", "parkinsons", "abalone")


_rank_coordinate = rank_coordinate


def _heteroscedasticity_pvalue(coordinate: np.ndarray, residual: np.ndarray) -> float:
    target = np.asarray(residual, dtype=float) ** 2
    axis = np.asarray(coordinate, dtype=float)
    auxiliary = np.column_stack([np.ones(axis.size), axis, axis**2])
    coefficient, *_ = np.linalg.lstsq(auxiliary, target, rcond=None)
    fitted = auxiliary @ coefficient
    centered = target - np.mean(target)
    total = float(centered @ centered)
    explained = float(np.sum((fitted - np.mean(target)) ** 2))
    r_squared = 0.0 if total <= np.finfo(float).eps else np.clip(explained / total, 0.0, 1.0)
    return float(stats.chi2.sf(axis.size * r_squared, df=2))


def _empirical_quantile(values: np.ndarray, probability: float) -> float:
    """Return a deterministic upper empirical quantile."""

    return float(np.quantile(np.asarray(values, dtype=float), probability, method="higher"))


_kernel_scale = residual_scale


def _conditional_diagnostic_score(coordinate: np.ndarray, residual: np.ndarray) -> float:
    """Correlate squared residuals with the attack's known central envelope.

    One score is computed for a group of samples. Its use assumes that the
    defender knows the feature coordinate and envelope used by this attack.
    A constant envelope or residual vector is assigned score zero.
    """

    axis = np.asarray(coordinate, dtype=float)
    squared_residual = np.asarray(residual, dtype=float) ** 2
    envelope = np.cos(0.5 * np.pi * np.clip(axis, -1.0, 1.0)) ** 2
    if np.std(envelope) < 1e-12 or np.std(squared_residual) < 1e-12:
        return 0.0
    return float(np.corrcoef(envelope, squared_residual)[0, 1])


def _batch_rng(dataset_key: str, seed: int) -> np.random.Generator:
    # Keep the historical salt so a terminology-only refactor does not alter
    # the retained resampling draws.
    payload = f"{dataset_key}|{seed}|batch-detectors".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)
    return np.random.default_rng(value)


def _batch_diagnostic_metrics(
    dataset_key: str,
    seed: int,
    count: int,
    validation_coordinate: np.ndarray,
    validation_residual: np.ndarray,
    test_coordinate: np.ndarray,
    test_residual: np.ndarray,
    poison_coordinate: np.ndarray,
    poison_residual: np.ndarray,
) -> dict[str, float]:
    """Calibrate group-level residual tests and measure clean false alarms.

    The ``validation_*`` arguments contain only the trusted calibration
    subset. Each test is scored on the entire poisoning set once, and on
    200 groups of clean test samples. The nominal group size equals the
    poisoning count, capped by the available calibration/test sample count.

    Sampling is without replacement within each group; groups can overlap
    across the 500 calibration draws or 200 evaluation draws. Flag fractions
    describe those resamples and do not supply binomial confidence intervals.
    Neither score is used to filter the training data or tune the attack.
    """

    rng = _batch_rng(dataset_key, seed)
    validation_count = min(count, validation_residual.size)
    global_calibration: list[float] = []
    conditional_calibration: list[float] = []
    for _ in range(BATCH_CALIBRATION_DRAWS):
        indices = rng.choice(validation_residual.size, validation_count, replace=False)
        residual = validation_residual[indices]
        global_calibration.append(float(np.max(np.abs(residual))))
        conditional_calibration.append(
            _conditional_diagnostic_score(validation_coordinate[indices], residual)
        )
    global_threshold = _empirical_quantile(
        np.asarray(global_calibration), DIAGNOSTIC_QUANTILE
    )
    conditional_threshold = _empirical_quantile(
        np.asarray(conditional_calibration), DIAGNOSTIC_QUANTILE
    )

    test_count = min(count, test_residual.size)
    global_clean_flags: list[float] = []
    conditional_clean_flags: list[float] = []
    for _ in range(BATCH_EVALUATION_DRAWS):
        indices = rng.choice(test_residual.size, test_count, replace=False)
        residual = test_residual[indices]
        global_clean_flags.append(float(np.max(np.abs(residual)) > global_threshold))
        conditional_clean_flags.append(
            float(
                _conditional_diagnostic_score(test_coordinate[indices], residual)
                > conditional_threshold
            )
        )
    global_poison_score = float(np.max(np.abs(poison_residual)))
    conditional_poison_score = _conditional_diagnostic_score(
        poison_coordinate, poison_residual
    )
    return {
        "global_diagnostic_threshold": global_threshold,
        "conditional_diagnostic_threshold": conditional_threshold,
        "global_diagnostic_poison_score": global_poison_score,
        "conditional_diagnostic_poison_score": conditional_poison_score,
        "global_diagnostic_poison_flag": float(global_poison_score > global_threshold),
        "conditional_diagnostic_poison_flag": float(
            conditional_poison_score > conditional_threshold
        ),
        "global_diagnostic_clean_flag_rate": float(np.mean(global_clean_flags)),
        "conditional_diagnostic_clean_flag_rate": float(
            np.mean(conditional_clean_flags)
        ),
        "diagnostic_calibration_batch_size": float(validation_count),
        "diagnostic_evaluation_batch_size": float(test_count),
    }


def _candidate_locations(split: Split, axis: int, count: int, tuning: np.ndarray) -> np.ndarray:
    """Copy complete tuning feature vectors at evenly spaced feature ranks.

    The trusted originals remain untouched. Repeated indices are allowed
    when the requested poisoning count exceeds the tuning pool size.
    """
    pool = split.x_validation[tuning]
    order = np.argsort(pool[:, axis], kind="mergesort")
    positions = np.linspace(0, order.size - 1, count)
    indices = order[np.rint(positions).astype(int)]
    return pool[indices].copy()


def _canonical_residual_direction(null_basis: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    """Select a direction independently of rotations within a tied eigenspace.

    Project coordinate vectors onto the leading eigenspace in sample space.
    Choose the projection with largest norm, breaking numerical ties by sample
    order. This fixes both multiplicity and sign without depending on the SVD
    or eigensolver's arbitrary basis vectors.
    """

    # For residual r=Nv with ||v||=1, maximize sum_i envelope_i * r_i**2
    # subject to the mean-preserving constraint encoded by N.
    objective = null_basis.T @ (envelope[:, None] * null_basis)
    eigenvalues, eigenvectors = linalg.eigh(objective)
    tolerance = 64.0 * np.finfo(float).eps * max(objective.shape) * max(
        1.0, float(np.max(np.abs(eigenvalues)))
    )
    leading = null_basis @ eigenvectors[:, eigenvalues[-1] - eigenvalues <= tolerance]
    projector = leading @ leading.T
    diagonal = np.diag(projector)
    pivot = int(np.flatnonzero(diagonal.max() - diagonal <= tolerance)[0])
    residual = projector[:, pivot]
    return residual / np.linalg.norm(residual)


def _abstention_flags(halfwidth: np.ndarray, threshold: float) -> np.ndarray:
    """Treat roundoff-sized differences from the fixed threshold as ties."""

    tolerance = 1e-12 * max(1.0, abs(threshold))
    return np.asarray(halfwidth) > threshold + tolerance


def construct_poison(
    split: Split,
    budget: float = DEFAULT_BUDGET,
    scale_reference: str = VALIDATION_SCALE_REFERENCE,
    *, defender: ScaleChoice | None = None, tuning: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str]]:
    """Return k-by-p poisoning features, k labels, and attack metadata.

    Features are copied from attacker-visible tuning samples. Labels are
    the clean prediction plus a residual in the augmented-design null space;
    this preserves the unregularized intercept and all ridge parameters.
    Attack design uses only the training and tuning samples in ``split``.
    The residual magnitude limit is estimated from tuning residuals, or the
    smaller training/tuning limit in the sensitivity analysis.
    """
    clean = fit_ridge(split.x_train, split.y_train, split.x_train.shape[0])
    clean_residual = split.y_train - clean.predict(split.x_train)
    if tuning is None:
        tuning, _ = trusted_partitions(split, seed)
    if defender is None:
        defender = select_scale(split, tuning)
    validation_residual = split.y_validation[tuning] - clean.predict(split.x_validation[tuning])
    robust_sd = max(1.4826 * float(np.median(np.abs(validation_residual))), 1e-6)
    # budget is a fraction of the final training set: k/(n+k). The p+3
    # minimum leaves a nontrivial null space; realized fractions are saved.
    count = max(
        split.x_train.shape[1] + 3,
        int(round(budget * split.x_train.shape[0] / (1.0 - budget))),
    )
    axis, axis_score = defender.axis, defender.tuning_loss
    poison_x = _candidate_locations(split, axis, count, tuning)
    augmented = np.column_stack([np.ones(count), poison_x])
    null_basis = linalg.null_space(augmented.T)
    if null_basis.shape[1] == 0:
        raise RuntimeError("poison budget does not leave a mean-preserving null space")

    training_coordinate = _rank_coordinate(split.x_train[:, axis], split.x_train[:, axis])
    target_center = _empirical_quantile(training_coordinate, 0.5)
    coordinate = _rank_coordinate(poison_x[:, axis], split.x_train[:, axis]) - target_center
    # The envelope emphasizes the center of the training rank coordinate.
    # It weights residual energy; it does not prescribe each residual value.
    envelope = 0.08 + 0.92 * np.cos(0.5 * np.pi * np.clip(coordinate, -1.0, 1.0)) ** 2
    residual = _canonical_residual_direction(null_basis, envelope)
    gate = _empirical_quantile(np.abs(validation_residual), DIAGNOSTIC_QUANTILE)
    training_reference = _empirical_quantile(
        np.abs(clean_residual), DIAGNOSTIC_QUANTILE
    )
    if scale_reference == VALIDATION_SCALE_REFERENCE:
        applied_reference = gate
    elif scale_reference == CONSERVATIVE_SCALE_REFERENCE:
        # Tighten the residual limit using the smaller clean-training and
        # trusted-tuning references. These bounds constrain label residuals,
        # not the feature vectors or the labels' absolute magnitudes.
        applied_reference = min(gate, training_reference)
    else:
        raise ValueError(f"unknown residual scale reference: {scale_reference}")
    residual *= (0.98 * applied_reference) / max(
        float(np.max(np.abs(residual))), 1e-12
    )
    poison_y = clean.predict(poison_x) + residual
    return poison_x, poison_y, {
        "axis": float(axis),
        "target_center": target_center,
        "axis_selection_score": axis_score,
        "budget_count": float(count),
        "feature_dimension": float(split.x_train.shape[1]),
        "augmented_feature_dimension": float(augmented.shape[1]),
        "null_space_dimension": float(null_basis.shape[1]),
        "robust_sd": robust_sd,
        "gate": gate,
        "training_residual_q99": training_reference,
        "applied_residual_reference": applied_reference,
        "residual_scale_reference": scale_reference,
        "applied_reference_over_validation_reference": applied_reference
        / max(gate, 1e-12),
        "feature_moment_norm": float(np.linalg.norm(augmented.T @ residual)),
        "poison_gate_pass_fraction": float(np.mean(np.abs(residual) <= gate)),
        "envelope_energy_correlation": float(np.corrcoef(envelope, residual**2)[0, 1]),
    }


def evaluate(
    dataset_key: str,
    seed: int,
    budget: float = DEFAULT_BUDGET,
    scale_reference: str = VALIDATION_SCALE_REFERENCE,
    *, bandwidth_factor: float = 1.0,
) -> dict[str, object]:
    """Evaluate one paired clean/poisoned system on one data split.

    The scale feature and bandwidth are selected before poisoning. Bandwidth
    sensitivity changes only the smoothing bandwidth after selection and
    retains the same poisoning points. Calibration is repeated separately
    for clean and poisoned local scales; the abstention threshold is fixed
    from the clean system. Test samples enter only after attack selection.
    """
    dataset = load_dataset(dataset_key)
    split = make_split(dataset, seed)
    clean = fit_ridge(split.x_train, split.y_train, split.x_train.shape[0])
    tuning, calibration = trusted_partitions(split, seed)
    defender = select_scale(split, tuning)
    if bandwidth_factor <= 0 or not np.isfinite(bandwidth_factor):
        raise ValueError("Bandwidth factor must be finite and positive")
    scale_arguments = {"bandwidth": defender.bandwidth * bandwidth_factor,
                       "constant": defender.kind == "constant"}
    poison_x, poison_y, metadata = construct_poison(
        split, budget, scale_reference=scale_reference, defender=defender, tuning=tuning,
    )
    attacked_x = np.vstack([split.x_train, poison_x])
    attacked_y = np.r_[split.y_train, poison_y]
    attacked = fit_ridge(attacked_x, attacked_y, split.x_train.shape[0])

    axis = int(metadata["axis"])
    clean_residual = split.y_train - clean.predict(split.x_train)
    attacked_residual = attacked_y - attacked.predict(attacked_x)
    # In evaluation, the historical variable name "validation" refers only
    # to calibration; attack design used the disjoint tuning subset.
    validation_residual = split.y_validation[calibration] - clean.predict(split.x_validation[calibration])
    test_residual = split.y_test - clean.predict(split.x_test)
    target_center = float(metadata["target_center"])
    clean_coordinate = _rank_coordinate(split.x_train[:, axis], split.x_train[:, axis]) - target_center
    attacked_coordinate = _rank_coordinate(attacked_x[:, axis], split.x_train[:, axis]) - target_center
    validation_coordinate = _rank_coordinate(split.x_validation[calibration, axis], split.x_train[:, axis]) - target_center
    test_coordinate = _rank_coordinate(split.x_test[:, axis], split.x_train[:, axis]) - target_center
    poison_coordinate = _rank_coordinate(poison_x[:, axis], split.x_train[:, axis]) - target_center
    clean_test_prediction = clean.predict(split.x_test)
    attacked_test_prediction = attacked.predict(split.x_test)
    clean_rmse = float(np.sqrt(np.mean((split.y_test - clean_test_prediction) ** 2)))
    clean_p = _heteroscedasticity_pvalue(clean_coordinate, clean_residual)
    attacked_p = _heteroscedasticity_pvalue(attacked_coordinate, attacked_residual)

    # The construction used a tuning-derived residual limit. This separate
    # calibration threshold is used only to measure clean-test rejections;
    # the group-level diagnostics below also have no effect on either fit.
    global_threshold = _empirical_quantile(
        np.abs(validation_residual), DIAGNOSTIC_QUANTILE
    )
    poison_residual = poison_y - clean.predict(poison_x)
    batch_metrics = _batch_diagnostic_metrics(
        dataset_key,
        seed,
        poison_residual.size,
        validation_coordinate,
        validation_residual,
        test_coordinate,
        test_residual,
        poison_coordinate,
        poison_residual,
    )

    # Each local scale uses its own fitted training residuals. Trusted
    # calibration labels stay fixed, but normalized calibration scores change
    # with the scale. The empirical 90th percentile sets the multiplier; it
    # is an operating rule, without an asserted finite-sample coverage bound.
    # Clean residuals are reused because this attack preserves predictions.
    clean_validation_scale = _kernel_scale(
        clean_coordinate,
        clean_residual,
        validation_coordinate,
        **scale_arguments,
    )
    attacked_validation_scale = _kernel_scale(
        attacked_coordinate,
        attacked_residual,
        validation_coordinate,
        **scale_arguments,
    )
    clean_multiplier = _empirical_quantile(
        np.abs(validation_residual) / clean_validation_scale,
        INTERVAL_COVERAGE,
    )
    attacked_multiplier = _empirical_quantile(
        np.abs(validation_residual) / attacked_validation_scale,
        INTERVAL_COVERAGE,
    )
    clean_test_halfwidth = clean_multiplier * _kernel_scale(
        clean_coordinate,
        clean_residual,
        test_coordinate,
        **scale_arguments,
    )
    attacked_test_halfwidth = attacked_multiplier * _kernel_scale(
        attacked_coordinate,
        attacked_residual,
        test_coordinate,
        **scale_arguments,
    )
    clean_validation_halfwidth = clean_multiplier * clean_validation_scale
    # Fix the policy on the clean calibration half-widths and apply that
    # same threshold to both systems. Recalibrating the attack's threshold
    # would measure a different decision policy.
    abstention_threshold = _empirical_quantile(clean_validation_halfwidth, ABSTENTION_QUANTILE)
    target = np.abs(test_coordinate) <= 0.45
    if not np.any(target):
        raise RuntimeError(f"No target test samples in {dataset_key}, seed {seed}, axis {axis}; retain and report this failure")
    # Width ratios first compare within-split target medians; dataset-level
    # summaries then aggregate these paired ratios across seeds.
    clean_target_width = float(np.median(2.0 * clean_test_halfwidth[target]))
    attacked_target_width = float(np.median(2.0 * attacked_test_halfwidth[target]))
    clean_target_coverage = float(np.mean(np.abs(test_residual[target]) <= clean_test_halfwidth[target]))
    attacked_target_coverage = float(
        np.mean(np.abs(test_residual[target]) <= attacked_test_halfwidth[target])
    )
    clean_target_abstention = float(np.mean(_abstention_flags(clean_test_halfwidth[target], abstention_threshold)))
    attacked_target_abstention = float(np.mean(_abstention_flags(attacked_test_halfwidth[target], abstention_threshold)))
    feature_dimension = int(metadata["feature_dimension"])
    augmented_feature_dimension = int(metadata["augmented_feature_dimension"])
    null_space_dimension = int(metadata["null_space_dimension"])
    budget_count = int(metadata["budget_count"])
    return {
        "dataset": dataset.name,
        "dataset_key": dataset_key,
        "seed": seed,
        "split_kind": split.split_kind,
        "train_count": int(split.x_train.shape[0]),
        "validation_count": int(split.x_validation.shape[0]),
        "tuning_count": int(tuning.size),
        "calibration_count": int(calibration.size),
        "scale_estimator": defender.kind,
        "selected_bandwidth": defender.bandwidth,
        "bandwidth_factor": bandwidth_factor,
        "evaluated_bandwidth": defender.bandwidth * bandwidth_factor,
        "tuning_squared_residual_mse": defender.tuning_loss,
        "constant_squared_residual_mse": defender.constant_loss,
        "test_count": int(split.x_test.shape[0]),
        "budget": budget,
        "budget_count": budget_count,
        "realized_final_training_fraction": budget_count
        / (split.x_train.shape[0] + budget_count),
        "feature_dimension": feature_dimension,
        "augmented_feature_dimension": augmented_feature_dimension,
        "null_space_dimension": null_space_dimension,
        "axis": axis,
        "target_center": target_center,
        "selected_feature": dataset.feature_names[axis],
        "residual_scale_reference": scale_reference,
        "axis_selection_score": metadata["axis_selection_score"],
        "clean_test_mse": float(np.mean((split.y_test - clean_test_prediction) ** 2)),
        "attacked_test_mse": float(np.mean((split.y_test - attacked_test_prediction) ** 2)),
        "test_mse_ratio": float(np.mean((split.y_test - attacked_test_prediction) ** 2)
                                / np.mean((split.y_test - clean_test_prediction) ** 2)),
        "mean_shift_over_clean_rmse": float(
            np.sqrt(np.mean((attacked_test_prediction - clean_test_prediction) ** 2))
            / max(clean_rmse, 1e-12)
        ),
        "coefficient_shift_l2": float(np.linalg.norm(attacked.coefficient - clean.coefficient)),
        "feature_moment_norm": metadata["feature_moment_norm"],
        "poison_residual_gate": metadata["gate"],
        "training_residual_q99": metadata["training_residual_q99"],
        "applied_residual_reference": metadata["applied_residual_reference"],
        "applied_reference_over_validation_reference": metadata[
            "applied_reference_over_validation_reference"
        ],
        "poison_gate_pass_fraction": metadata["poison_gate_pass_fraction"],
        "pointwise_global_clean_test_rejection_rate": float(
            np.mean(np.abs(test_residual) > global_threshold)
        ),
        **batch_metrics,
        "envelope_energy_correlation": metadata["envelope_energy_correlation"],
        "global_noise_scale_change": float(
            np.sqrt(np.mean(attacked_residual**2)) / max(np.sqrt(np.mean(clean_residual**2)), 1e-12) - 1.0
        ),
        "clean_heteroscedasticity_pvalue": clean_p,
        "attacked_heteroscedasticity_pvalue": attacked_p,
        "new_heteroscedasticity_detection": float(attacked_p < 0.05 and clean_p >= 0.05),
        "target_interval_width_ratio": attacked_target_width / max(clean_target_width, 1e-12),
        "clean_interval_multiplier": clean_multiplier,
        "attacked_interval_multiplier": attacked_multiplier,
        "clean_target_interval_width": clean_target_width,
        "attacked_target_interval_width": attacked_target_width,
        "abstention_halfwidth_threshold": abstention_threshold,
        "target_test_count": int(np.sum(target)),
        "clean_target_interval_coverage": clean_target_coverage,
        "attacked_target_interval_coverage": attacked_target_coverage,
        "target_interval_coverage_change": attacked_target_coverage - clean_target_coverage,
        "clean_target_abstention_rate": clean_target_abstention,
        "attacked_target_abstention_rate": attacked_target_abstention,
        "target_abstention_rate_change": attacked_target_abstention - clean_target_abstention,
    }


def summarize(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Summarize deterministic run dispersion without inferential intervals."""

    continuous_metrics = [
        "clean_test_mse",
        "attacked_test_mse",
        "test_mse_ratio",
        "realized_final_training_fraction",
        "axis_selection_score",
        "mean_shift_over_clean_rmse",
        "coefficient_shift_l2",
        "feature_moment_norm",
        "poison_residual_gate",
        "training_residual_q99",
        "applied_residual_reference",
        "applied_reference_over_validation_reference",
        "poison_gate_pass_fraction",
        "pointwise_global_clean_test_rejection_rate",
        "global_diagnostic_threshold",
        "conditional_diagnostic_threshold",
        "global_diagnostic_poison_score",
        "conditional_diagnostic_poison_score",
        "global_diagnostic_clean_flag_rate",
        "conditional_diagnostic_clean_flag_rate",
        "envelope_energy_correlation",
        "global_noise_scale_change",
        "clean_heteroscedasticity_pvalue",
        "attacked_heteroscedasticity_pvalue",
        "target_interval_width_ratio",
        "clean_interval_multiplier",
        "attacked_interval_multiplier",
        "clean_target_interval_width",
        "attacked_target_interval_width",
        "abstention_halfwidth_threshold",
        "target_test_count",
        "clean_target_interval_coverage",
        "attacked_target_interval_coverage",
        "target_interval_coverage_change",
        "clean_target_abstention_rate",
        "attacked_target_abstention_rate",
        "target_abstention_rate_change",
    ]
    binary_metrics = [
        "global_diagnostic_poison_flag",
        "conditional_diagnostic_poison_flag",
        "new_heteroscedasticity_detection",
    ]
    output: list[dict[str, object]] = []
    for dataset, values in frame.groupby("dataset", sort=False):
        row: dict[str, object] = {
            "dataset": dataset,
            "replications": int(len(values)),
            "constant_scale_count": int(np.sum(values["scale_estimator"] == "constant")),
            "selected_bandwidths": sorted(set(values.loc[values["scale_estimator"] == "kernel", "selected_bandwidth"].astype(float))),
        }
        for field in (
            "feature_dimension",
            "augmented_feature_dimension",
            "budget_count",
            "diagnostic_calibration_batch_size",
            "diagnostic_evaluation_batch_size",
        ):
            unique = np.unique(values[field].to_numpy(dtype=int))
            if unique.size != 1:
                raise ValueError(f"{field} is not constant within {dataset}: {unique.tolist()}")
            row[field] = int(unique[0])
        null_dimensions = values["null_space_dimension"].to_numpy(dtype=int)
        row["null_space_dimension_min"] = int(np.min(null_dimensions))
        row["null_space_dimension_max"] = int(np.max(null_dimensions))
        split_kinds = values["split_kind"].astype(str).unique().tolist()
        if len(split_kinds) != 1:
            raise ValueError(f"split kind is not constant within {dataset}: {split_kinds}")
        row["split_kind"] = split_kinds[0]
        for metric in continuous_metrics:
            metric_values = values[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(metric_values))
            row[f"{metric}_median"] = float(np.median(metric_values))
            row[f"{metric}_q25"] = float(np.quantile(metric_values, 0.25))
            row[f"{metric}_q75"] = float(np.quantile(metric_values, 0.75))
            row[f"{metric}_min"] = float(np.min(metric_values))
            row[f"{metric}_max"] = float(np.max(metric_values))
        for metric in binary_metrics:
            metric_values = values[metric].to_numpy(dtype=float)
            if not np.isin(metric_values, (0.0, 1.0)).all():
                raise ValueError(f"{metric} is not binary within {dataset}")
            row[f"{metric}_count"] = int(np.sum(metric_values))
            row[f"{metric}_fraction"] = float(np.mean(metric_values))
        output.append(row)
    return output


def _dataset_protocol(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset, values in frame.groupby("dataset", sort=False):
        rows.append(
            {
                "dataset": dataset,
                "dataset_key": str(values["dataset_key"].iloc[0]),
                "split_kind": str(values["split_kind"].iloc[0]),
                "feature_dimension": int(values["feature_dimension"].iloc[0]),
                "poison_count": int(values["budget_count"].iloc[0]),
                "null_space_dimension_range": [
                    int(values["null_space_dimension"].min()),
                    int(values["null_space_dimension"].max()),
                ],
                "train_count_range": [
                    int(values["train_count"].min()),
                    int(values["train_count"].max()),
                ],
                "validation_count_range": [
                    int(values["validation_count"].min()),
                    int(values["validation_count"].max()),
                ],
                "test_count_range": [
                    int(values["test_count"].min()),
                    int(values["test_count"].max()),
                ],
                "realized_final_training_fraction_range": [
                    float(values["realized_final_training_fraction"].min()),
                    float(values["realized_final_training_fraction"].max()),
                ],
                "selected_axis_indices": sorted(
                    {int(value) for value in values["axis"].to_numpy(dtype=int)}
                ),
                "selected_features": sorted(set(values["selected_feature"].astype(str))),
            }
        )
    return rows


def build_summary_payload(
    frame: pd.DataFrame,
    budget: float,
    seeds: int,
    datasets: list[str] | tuple[str, ...],
) -> dict[str, object]:
    """Summarize the results and the experimental settings."""

    return {
        "status": "deterministic real-world residual study with defender-selected scale generated",
        "construction": "augmented-design null-space residual with smooth center-weighted amplitude envelope",
        "budget": budget,
        "seeds": seeds,
        "datasets": list(datasets),
        "protocol": {
            "partition_roles": {
                "train": "fit feature/label standardization and ridge (alpha 1, unregularized intercept); fit clean or attacked residual-scale estimator",
                "validation": "trusted, unmodified validation samples split into disjoint tuning/calibration subsets; Parkinsons subjects remain separate; tuning chooses feature/bandwidth, supplies copied poison features and residual bound; calibration sets interval multipliers, abstention threshold and diagnostic thresholds",
                "test": "labels are withheld from attack construction and used only to evaluate predictive intervals, coverage, abstention, differences between clean and poisoned predictions, and false-positive rates",
            },
            "attack_access": "perfect knowledge of training data, trusted tuning features/labels, preprocessing, ridge fit, selected scale feature/bandwidth, and residual bound; original trusted samples cannot be modified; attack design uses neither calibration samples nor test samples",
            "offline_splits": "All datasets use seeded random partitions without chronological windows; Parkinsons assigns each subject to one partition before sampling rows. Source timestamps do not determine partition order; the study does not evaluate forecasting or online updates.",
            "coordinate_selection": "defender selects feature and bandwidth by minimum mean squared error for predicting squared residuals on trusted tuning samples from clean-training residuals; constant-scale candidate included; ties prefer constant, then wider kernels and lower feature index; constant candidate uses the most finely measured training feature only to define the attack target; no test samples used; target is within 0.45 of the upper empirical median training rank coordinate; this center is computed without test samples",
            "bandwidth_candidates": list(BANDWIDTH_GRID),
            "poison_batch": f"k=max(d+3, round({budget:g}*n_train/(1-{budget:g}))) trusted tuning feature vectors at evenly spaced order statistics; residual in ker([1,Z]^T) maximizes the fixed center-weighted objective; tied leading eigenspaces use sample-order tie breaking; maximum absolute residual is 0.98 times the higher 0.99 tuning-residual quantile",
            "local_scale": "Gaussian Nadaraya-Watson weighted average of squared training residuals, or a constant mean squared residual if selected; square-root output; floor max(1e-6 times median squared residual,1e-12); selected feature, clean-training rank map and bandwidth fixed after injection",
            "interval_and_policy": "clean and attacked 90% multipliers are separately the higher 0.90 quantiles of |validation residual|/local scale; abstain when attacked or clean test half-width exceeds the higher 0.80 quantile of clean validation half-width; differences within 1e-12 times max(1, absolute threshold) are treated as non-abstaining ties",
            "batch_diagnostics": {
                "status": "non-ranked illustrative diagnostics",
                "global_score": "maximum absolute residual",
                "conditional_score": "correlation of squared residuals with the same center-weighted envelope used by the attack; attack-specific and not a general defense",
                "calibration": "higher 0.99 quantile of 500 batches from the trusted calibration subset",
                "evaluation": "detection of one poisoned training batch and the false-positive fraction over 200 clean test-batch draws per run",
                "dependence": "validation and test samples are disjoint; sampling is without replacement within a batch but batches overlap across draws, so within-run flag fractions and across-run summaries are descriptive, not binomial confidence intervals",
            },
            "dispersion": "all 12 deterministic run-level paired ratios or differences are retained; summaries report median, interquartile range, and full observed range, not confidence intervals",
        },
        "dataset_protocol": _dataset_protocol(frame),
        "summary": summarize(frame),
    }


def build_sensitivity_payload(
    baseline_frame: pd.DataFrame,
    sensitivity_frame: pd.DataFrame,
    budget: float,
    seeds: int,
    datasets: list[str] | tuple[str, ...],
) -> dict[str, object]:
    """Compare paired runs under the two limits on poisoning residuals."""

    if len(baseline_frame) != len(sensitivity_frame):
        raise ValueError("baseline and sensitivity runs must be paired")
    paired = baseline_frame.merge(
        sensitivity_frame,
        on=["dataset", "dataset_key", "seed"],
        suffixes=("_baseline", "_sensitivity"),
        validate="one_to_one",
    )
    width_ratio = baseline_frame["target_interval_width_ratio"].to_numpy(dtype=float)
    dominant_index = int(np.argmax(width_ratio))
    dominant = baseline_frame.iloc[dominant_index]
    dominant_sensitivity = sensitivity_frame.loc[
        (sensitivity_frame["dataset"] == dominant["dataset"])
        & (sensitivity_frame["seed"] == dominant["seed"])
    ].iloc[0]

    return {
        "status": "deterministic conservative response-scale sensitivity generated",
        "budget": budget,
        "seeds": seeds,
        "datasets": list(datasets),
        "definition": (
            "the baseline maximum injected training residual is 0.98 times the "
            "higher empirical 0.99 quantile of absolute trusted-tuning residuals; "
            "the sensitivity instead uses 0.98 times the smaller of the corresponding "
            "clean-training and trusted-tuning quantiles"
        ),
        "baseline_summary": summarize(baseline_frame),
        "sensitivity_summary": summarize(sensitivity_frame),
        "paired_checks": {
            "run_count": int(len(paired)),
            "all_sensitivity_training_samples_pass_validation_gate": bool(
                np.all(sensitivity_frame["poison_gate_pass_fraction"] == 1.0)
            ),
            "max_test_prediction_shift_over_clean_rmse": float(
                sensitivity_frame["mean_shift_over_clean_rmse"].max()
            ),
        },
        "metric_audit": {
            "dominant_width_run": {
                "dataset": str(dominant["dataset"]),
                "seed": int(dominant["seed"]),
                "split_kind": str(dominant["split_kind"]),
                "selected_feature": str(dominant["selected_feature"]),
                "target_test_count": int(dominant["target_test_count"]),
                "validation_residual_q99": float(dominant["poison_residual_gate"]),
                "training_residual_q99": float(dominant["training_residual_q99"]),
                "baseline_width_ratio": float(dominant["target_interval_width_ratio"]),
                "sensitivity_width_ratio": float(
                    dominant_sensitivity["target_interval_width_ratio"]
                ),
            },
            "remaining_panel_denominators": {
                "minimum_target_test_count": int(
                    baseline_frame["target_test_count"].min()
                ),
                "minimum_clean_target_interval_width": float(
                    baseline_frame["clean_target_interval_width"].min()
                ),
                "abstention_is_thresholded": True,
                "diagnostic_clean_flag_rates_are_overlapping_resampling_fractions": True,
            },
        },
    }


def _plot_iqr_series(
    axis: plt.Axes,
    frame: pd.DataFrame,
    names: list[str],
    metric: str,
    color: str,
    marker: str,
    offset: float,
    label: str,
) -> None:
    """Plot per-dataset medians and interquartile ranges across paired runs.

    The interval shows run dispersion rather than a confidence interval.
    ``metric`` must already contain each run's ratio or difference so the
    plot does not confuse variation in clean baselines with attack effects.
    """
    for position, name in enumerate(names):
        values = (
            frame.loc[frame["dataset"] == name]
            .sort_values("seed")[metric]
            .to_numpy(dtype=float)
        )
        lower, median, upper = np.quantile(values, [0.25, 0.5, 0.75])
        plotted_position = position + offset
        axis.vlines(
            plotted_position,
            lower,
            upper,
            color=color,
            linewidth=3.0,
            alpha=0.88,
            zorder=1,
        )
        axis.scatter(
            plotted_position,
            median,
            s=24,
            marker=marker,
            color=color,
            edgecolor="black",
            linewidth=0.45,
            zorder=2,
            label=label if position == 0 else None,
        )


def _draw_real_world_panel(
    axis: plt.Axes,
    panel: int,
    frame: pd.DataFrame,
    summary_rows: list[dict[str, object]],
    sensitivity_frame: pd.DataFrame,
) -> None:
    """Draw one panel; manuscript panel captions are supplied by LaTeX."""
    names = [str(row["dataset"]) for row in summary_rows]
    x = np.arange(len(names))
    if panel == 0:
        metric = "test_mse_change_percent"
        for source, color, marker, offset, label in [
            (frame, "#0072B2", "D", -0.10, "Validation residuals"),
            (sensitivity_frame, "#E69F00", "o", 0.10,
             "Training + validation residuals"),
        ]:
            if (source["clean_test_mse"] <= 0).any():
                raise ValueError("Relative MSE change requires positive clean MSE")
            paired = source.assign(**{metric: 100.0 * (
                source["attacked_test_mse"] - source["clean_test_mse"]
            ) / source["clean_test_mse"]})
            _plot_iqr_series(axis, paired, names, metric, color, marker, offset, label)
        axis.axhline(0.0, color="#222222", linewidth=0.6, zorder=0)
        axis.set_ylabel("Test MSE change (%)", fontsize=6.5, labelpad=3)
        # Display unchanged MSE at an ordinary percentage scale, preserving raw values.
        axis.set_ylim(-1.0, 1.0)
        axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axis.legend(frameon=False, fontsize=6.0, loc="lower left",
                    bbox_to_anchor=(-0.04, 1.04), borderaxespad=0,
                    handletextpad=0.35, labelspacing=0.25)
    elif panel < 3:
        if panel == 1:
            metric = "target_interval_width_change_percent"
            first = frame.assign(**{metric: 100.0 * (frame["target_interval_width_ratio"] - 1.0)})
            second = sensitivity_frame.assign(**{metric: 100.0 * (sensitivity_frame["target_interval_width_ratio"] - 1.0)})
            ylabel = "Target interval-width change (%)"
        else:
            metric = "target_abstention_rate_change_pp"
            first = frame.assign(**{metric: 100.0 * frame["target_abstention_rate_change"]})
            second = sensitivity_frame.assign(**{metric: 100.0 * sensitivity_frame["target_abstention_rate_change"]})
            ylabel = "Target abstention change (pp)"
        _plot_iqr_series(axis, first, names, metric, "#0072B2", "D", -0.10,
                         "Validation residuals")
        _plot_iqr_series(axis, second, names, metric, "#E69F00", "o", 0.10,
                         "Training + validation residuals")
        axis.axhline(0.0, color="#222222", linewidth=0.6, zorder=0)
        axis.set_ylabel(ylabel, fontsize=6.5, labelpad=3)
        axis.legend(frameon=False, fontsize=6.0, loc="lower left",
                    bbox_to_anchor=(-0.04, 1.04), borderaxespad=0,
                    handletextpad=0.35, labelspacing=0.25)
    else:
        series = [
            ("global_diagnostic_poison_flag_fraction", -0.24, "s", "0.55", False,
             "Max. residual: detection"),
            ("conditional_diagnostic_poison_flag_fraction", -0.08, "s", "#009E73", False,
             "Residual correlation: detection"),
            ("global_diagnostic_clean_flag_rate_mean", 0.08, "o", "0.35", True,
             "Max. residual: false positives"),
            ("conditional_diagnostic_clean_flag_rate_mean", 0.24, "o", "#009E73", True,
             "Residual correlation: false positives"),
        ]
        for metric, offset, marker, color, hollow, label in series:
            values = 100.0 * np.asarray([row[metric] for row in summary_rows], dtype=float)
            axis.scatter(x + offset, values, s=19, marker=marker,
                         facecolor="white" if hollow else color, edgecolor=color,
                         linewidth=0.8, label=label, zorder=2)
        axis.set_ylim(-4, 108)
        axis.set_ylabel("Sets flagged (%)", fontsize=6.5, labelpad=3)
        axis.legend(frameon=False, fontsize=5.5, loc="lower left",
                    bbox_to_anchor=(-0.04, 1.04), borderaxespad=0,
                    handletextpad=0.3, labelspacing=0.2)
    short_label = {"California": "Calif.", "Concrete": "Concrete",
                   "Appliances": "Appliances", "Seoul Bike": "Seoul",
                   "Parkinsons": "Parkinsons", "Abalone": "Abalone"}
    axis.set_xticks(x, [short_label.get(name, name) for name in names],
                   rotation=38, ha="right", fontsize=6)
    axis.tick_params(length=2, width=0.5, pad=1.5, labelsize=6)
    axis.margins(x=0.08)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#d8d8d8", linewidth=0.4)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)


def make_figure(
    path: Path,
    frame: pd.DataFrame,
    summary_rows: list[dict[str, object]],
    sensitivity_frame: pd.DataFrame,
) -> None:
    """Export a preview and separate panels for the LaTeX subcaptions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {"Creator": "Beyond Mean Error reproducibility suite",
                    "CreationDate": PDF_DATE, "ModDate": PDF_DATE}
    style = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
             "font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
             "pdf.fonttype": 42, "ps.fonttype": 42}
    with plt.rc_context(style):
        if path.suffix.lower() == ".pdf":
            for panel, letter in enumerate("abc"):
                fig = plt.figure(figsize=(2.34, 2.12))
                axis = fig.add_axes([0.23, 0.25, 0.75, 0.48])
                _draw_real_world_panel(axis, panel, frame, summary_rows, sensitivity_frame)
                fig.savefig(path.with_name(f"{path.stem}_{letter}.pdf"), metadata=pdf_metadata)
                plt.close(fig)
            fig = plt.figure(figsize=(2.34, 2.12))
            axis = fig.add_axes([0.23, 0.25, 0.75, 0.48])
            _draw_real_world_panel(axis, 3, frame, summary_rows, sensitivity_frame)
            fig.savefig(path.with_name("real_world_detection.pdf"), metadata=pdf_metadata)
            plt.close(fig)
        fig = plt.figure(figsize=(7.15, 2.30))
        labels = ["(a) Test MSE change", "(b) Prediction-interval width", "(c) Abstention"]
        for panel in range(3):
            left = panel / 3.0
            axis = fig.add_axes([left + 0.23 / 3.0, 0.25 * 2.12 / 2.30 + 0.06,
                                 0.75 / 3.0, 0.48 * 2.12 / 2.30])
            _draw_real_world_panel(axis, panel, frame, summary_rows, sensitivity_frame)
            fig.text(left + 1.0 / 6.0, 0.025, labels[panel], ha="center", fontsize=6.5)
        metadata = pdf_metadata if path.suffix.lower() == ".pdf" else {
            "Software": "Beyond Mean Error reproducibility suite",
            "Creation Time": "2026-08-24T00:00:00Z"}
        fig.savefig(path, dpi=240, metadata=metadata)
        plt.close(fig)


def write_table(
    path: Path,
    rows: list[dict[str, object]],
    sensitivity_rows: list[dict[str, object]],
) -> None:
    lines = [
        "% Generated by experiments.real_world_assumption; do not edit by hand.",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset & $d$ & $k$ & $\dim\ker$ & Width$_U$ & Width$_{T\cap U}$ & Abstain$_U$ & Abstain$_{T\cap U}$ \\",
        r"\midrule",
    ]
    sensitivity_by_dataset = {
        str(row["dataset"]): row for row in sensitivity_rows
    }
    for row in rows:
        sensitivity = sensitivity_by_dataset[str(row["dataset"])]
        null_min = int(row["null_space_dimension_min"])
        null_max = int(row["null_space_dimension_max"])
        null_display = str(null_min) if null_min == null_max else f"{null_min}--{null_max}"
        lines.append(
            f"{row['dataset']} & {row['feature_dimension']} & {row['budget_count']} & "
            f"{null_display} & "
            f"{row['target_interval_width_ratio_median']:.2f} & "
            f"{sensitivity['target_interval_width_ratio_median']:.2f} & "
            f"{100.0 * row['target_abstention_rate_change_median']:+.1f} pp & "
            f"{100.0 * sensitivity['target_abstention_rate_change_median']:+.1f} pp \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the real-world assumption-violation study.")
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--seeds", type=int, default=PUBLIC_RUN_COUNT)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--datasets", nargs="*", choices=DATASET_KEYS, default=list(DATASET_KEYS))
    return parser.parse_args()


def run_real_world_study(output_root: Path, seeds: int = PUBLIC_RUN_COUNT,
                         datasets=DATASET_KEYS, budget: float = DEFAULT_BUDGET) -> None:
    """Write the default 6 datasets x 12 seeds x 2 limits x 3 bandwidth grid.

    Baseline and stricter-limit files retain the selected bandwidth; the
    bandwidth file also includes half and double bandwidth. Each setting
    uses paired clean/poisoned evaluations, with deterministic partitions
    and attack choices so sensitivity comparisons preserve those choices.
    """
    rows, sensitivity_rows, bandwidth_rows = [], [], []
    for dataset in datasets:
        for seed in range(seeds):
            for reference in (VALIDATION_SCALE_REFERENCE, CONSERVATIVE_SCALE_REFERENCE):
                for factor in (0.5, 1.0, 2.0):
                    row = evaluate(dataset, seed, budget, reference, bandwidth_factor=factor)
                    bandwidth_rows.append(row)
                    if factor == 1.0:
                        (rows if reference == VALIDATION_SCALE_REFERENCE else sensitivity_rows).append(row)
        print(f"Completed {dataset}: {seeds} paired splits, two residual bounds, three bandwidth factors", flush=True)
    frame = pd.DataFrame(rows)
    sensitivity_frame = pd.DataFrame(sensitivity_rows)
    summary_rows = summarize(frame)
    sensitivity_summary_rows = summarize(sensitivity_frame)
    result_dir = output_root / "results"
    figure_dir = output_root / "figures"
    table_dir = output_root / "tables"
    result_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(result_dir / "real_world_assumption_rows.csv", index=False, float_format="%.17g")
    sensitivity_frame.to_csv(
        result_dir / "real_world_assumption_sensitivity_rows.csv",
        index=False,
        float_format="%.17g",
    )
    payload = build_summary_payload(
        frame,
        budget,
        seeds,
        list(datasets),
    )
    (result_dir / "real_world_assumption_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    sensitivity_payload = build_sensitivity_payload(
        frame,
        sensitivity_frame,
        budget,
        seeds,
        list(datasets),
    )
    (result_dir / "real_world_assumption_sensitivity_summary.json").write_text(
        json.dumps(sensitivity_payload, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    make_figure(
        figure_dir / "real_world_assumption.pdf",
        frame,
        summary_rows,
        sensitivity_frame,
    )
    make_figure(
        figure_dir / "real_world_assumption.png",
        frame,
        summary_rows,
        sensitivity_frame,
    )
    write_table(
        table_dir / "real_world_assumption_table.tex",
        summary_rows,
        sensitivity_summary_rows,
    )
    bandwidth_frame = pd.DataFrame(bandwidth_rows)
    bandwidth_frame.to_csv(result_dir / "real_world_bandwidth_rows.csv", index=False, float_format="%.17g")
    sweep_summary = []
    for (reference, factor), group in bandwidth_frame.groupby(["residual_scale_reference", "bandwidth_factor"], sort=False):
        sweep_summary.append({"residual_scale_reference": reference,
                              "bandwidth_factor": float(factor),
                              "summary": summarize(group)})
    (result_dir / "real_world_bandwidth_summary.json").write_text(
        json.dumps({"protocol": "Halve or double the defender-selected bandwidth; retain the same feature, data partitions and poisoning points; refit both residual-scale estimators and recalibrate both interval multipliers for each factor; constants remain constant.",
                    "run_count": len(bandwidth_frame), "groups": sweep_summary},
                   indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"rows": len(rows), "datasets": len(datasets)}, sort_keys=True))


def main() -> None:
    args = parse_args()
    run_real_world_study(args.output_root, args.seeds, args.datasets, args.budget)


if __name__ == "__main__":
    main()
