"""Independently verify every retained interval-sensitivity request.

Run after interval_sensitivity.py finishes. This module imports only the
dataset loader from baseline: fitting, splits, scale selection,
ranks, kernels, quantiles, attack directions, metrics and summaries are checked
here without calling the generator or the baseline numerical routines.
This is numerical/protocol verification, not a Lean or Z3 formalization.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.real_world_datasets import load_dataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATASETS = ("california", "concrete", "appliances", "seoul", "parkinsons", "abalone")
RATES = (.01, .025, .05, .10)
REGIONS = (("lower", .25), ("central", .50), ("upper", .75))
LIMITS = ("validation_q99", "min_training_validation_q99")
BANDWIDTHS = (1.60, .80, .40, .20, .10, .05)
SUMMARY_METRICS = ("target_width_change_percent", "target_coverage_change_pp",
                   "target_abstention_change_pp", "nontarget_width_change_percent",
                   "nontarget_abstention_change_pp", "residual_energy", "realized_rate")
POPULATION_SUFFIXES = ("clean_width", "poisoned_width", "width_change_percent",
                      "clean_coverage", "poisoned_coverage", "coverage_change_pp",
                      "clean_abstention", "poisoned_abstention", "abstention_change_pp",
                      "changed_decisions")
METRIC_COLUMNS = ("parameter_error", "residual_balance", "residual_energy",
                  "maximum_residual", "clean_interval_multiplier",
                  "poisoned_interval_multiplier", "abstention_threshold",
                  "prediction_change_rmse", "prediction_change_max",
                  "clean_test_mse", "poisoned_test_mse") + tuple(
                      f"{prefix}_{suffix}" for prefix in ("target", "nontarget")
                      for suffix in POPULATION_SUFFIXES)


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []
        self.maximum_differences = defaultdict(float)
        self.maxima = defaultdict(float)
        self.boundary_diagnostics = []

    def check(self, condition, label, context="", detail=None):
        self.checks += 1
        if not bool(condition):
            item = {"check": label, "context": context}
            if detail is not None:
                item["detail"] = detail
            self.failures.append(item)

    def equal(self, actual, expected, label, context=""):
        self.check(actual == expected, label, context,
                   {"actual": str(actual), "expected": str(expected)})

    def close(self, actual, expected, label, context="", *, atol=2e-10, rtol=2e-8):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        valid = a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        difference = float(np.max(np.abs(a-b))) if valid and a.size else 0.
        self.maximum_differences[label] = max(self.maximum_differences[label], difference)
        self.check(valid and np.allclose(a, b, atol=atol, rtol=rtol), label, context,
                   {"maximum_absolute_difference": difference, "atol": atol, "rtol": rtol,
                    "actual_shape": list(a.shape), "expected_shape": list(b.shape)})

    def maximum(self, name, value):
        self.maxima[name] = max(self.maxima[name], float(value))


def upper_quantile(values, probability):
    ordered = np.sort(np.asarray(values, dtype=float))
    return float(ordered[math.ceil(probability * (ordered.size - 1))])


def linear_quantiles(values):
    """Explicit linear interpolation used by the descriptive CSV summaries."""
    ordered = sorted(float(x) for x in values if not pd.isna(x))
    if not ordered:
        return None
    result = {}
    for label, probability in zip(("min", "q25", "median", "q75", "max"), (0, .25, .5, .75, 1)):
        position = probability * (len(ordered) - 1)
        lower, upper = math.floor(position), math.ceil(position)
        result[label] = ordered[lower] + (position-lower) * (ordered[upper]-ordered[lower])
    return result


def rank_map(values, training_reference):
    # Counting <= explicitly gives the upper rank and keeps equal values tied.
    rank = np.count_nonzero(np.asarray(training_reference)[None, :] <= np.asarray(values)[:, None], axis=1)
    return (2*rank + 1)/(len(training_reference)+1) - 1


def least_squares_ridge(x, y):
    """min ||y-[1,X]theta||^2 + ||theta[1:]||^2; intercept unpenalized."""
    dimension = x.shape[1]
    design = np.column_stack((np.ones(len(x)), x))
    regularizer = np.column_stack((np.zeros(dimension), np.eye(dimension)))
    return np.linalg.lstsq(np.vstack((design, regularizer)),
                           np.r_[y, np.zeros(dimension)], rcond=None)[0]


def predict(theta, x):
    return theta[0] + x @ theta[1:]


def weights(reference, query, bandwidth, kind):
    if kind == "constant":
        return np.ones((len(query), len(reference))) / len(reference)
    gaussian = np.exp(-((query[:, None] - reference[None, :]) ** 2)/(2*bandwidth**2))
    return gaussian / gaussian.sum(axis=1)[:, None]


def scales(kernel, residual):
    squares = residual * residual
    floor = max(float(np.median(squares))*1e-6, 1e-12)
    return np.sqrt(np.maximum(kernel @ squares, floor))


def interval_values(theta, reference_x, reference_y, calibration_x, calibration_y,
                    calibration_kernel, test_kernel):
    residual = reference_y - predict(theta, reference_x)
    cal_scale, test_scale = scales(calibration_kernel, residual), scales(test_kernel, residual)
    multiplier = upper_quantile(np.abs(calibration_y-predict(theta, calibration_x))/cal_scale, .90)
    return multiplier*cal_scale, multiplier*test_scale, multiplier


def abstention(halfwidth, threshold):
    return halfwidth > threshold + 1e-12*max(1., abs(threshold))


def independent_choice(case, theta):
    x, y = case["x_train"], case["y_train"]
    tx, ty = case["x_tuning"], case["y_tuning"]
    residual = y-predict(theta, x)
    tuning_squared = (ty-predict(theta, tx))**2
    constant_loss = float(np.mean((tuning_squared-np.mean(residual**2))**2))
    axis = max(range(x.shape[1]), key=lambda j: len(set(x[:, j])))
    selected = ("constant", axis, 0.)
    best_loss = constant_loss
    tolerance = 1e-12*max(constant_loss, 1e-12)
    rank_pairs = [(rank_map(x[:, j], x[:, j]), rank_map(tx[:, j], x[:, j]))
                  for j in range(x.shape[1])]
    for bandwidth in BANDWIDTHS:
        for axis, (reference, query) in enumerate(rank_pairs):
            if len(set(x[:, axis])) < 2:
                continue
            estimate = scales(weights(reference, query, bandwidth, "kernel"), residual)**2
            loss = float(np.mean((tuning_squared-estimate)**2))
            if loss < best_loss - tolerance:
                selected, best_loss = ("kernel", axis, bandwidth), loss
    return selected


def null_and_direction(xp, training_reference, axis, center):
    augmented = np.column_stack((np.ones(len(xp)), xp))
    _, singular, vh = np.linalg.svd(augmented.T, full_matrices=True)
    cutoff = np.finfo(float).eps * max(augmented.shape) * singular[0]
    rank = int(np.count_nonzero(singular > cutoff))
    null = vh[rank:].T
    if null.shape[1] == 0:
        return rank, None, {"rank_cutoff": float(cutoff), "smallest_singular_value": float(singular[-1])}
    coordinate = rank_map(xp[:, axis], training_reference)-center
    envelope = .08+.92*np.cos(.5*np.pi*np.clip(coordinate, -1, 1))**2
    objective = (null.T * envelope) @ null
    eigenvalues, eigenvectors = np.linalg.eigh(objective)
    tolerance = 64*np.finfo(float).eps*max(objective.shape)*max(1., np.max(np.abs(eigenvalues)))
    leading = null @ eigenvectors[:, eigenvalues[-1]-eigenvalues <= tolerance]
    projector = leading @ leading.T
    diagonal = np.diag(projector)
    pivot = next(i for i, value in enumerate(diagonal) if diagonal.max()-value <= tolerance)
    direction = projector[:, pivot]
    direction /= np.linalg.norm(direction)
    direction /= max(float(np.max(np.abs(direction))), 1e-12)
    return rank, direction, {"rank_cutoff": float(cutoff), "leading_multiplicity": int(leading.shape[1]),
                            "pivot": pivot, "leading_eigenvalue": float(eigenvalues[-1])}


def seeded(*values):
    digest = hashlib.sha256("|".join(map(str, values)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % 2**32


def expected_partitions(data, seed):
    count = min(len(data.y), 1200)
    nt, nv = math.floor(.60*count), math.floor(.20*count)
    if data.groups is None:
        order = np.random.default_rng(seeded(data.name, seed, "split")).permutation(len(data.y))[:count]
        train, validation, test = order[:nt], order[nt:nt+nv], order[nt+nv:]
    else:
        groups = np.random.default_rng(seeded(data.name, seed, "group-split")).permutation(np.unique(data.groups))
        a = max(1, math.floor(.6*len(groups)))
        b = min(max(a+1, math.floor(.8*len(groups))), len(groups)-1)
        parts = []
        for label, block, target in zip(("train", "validation", "test"),
                                         (groups[:a], groups[a:b], groups[b:]), (nt, nv, count-nt-nv)):
            pool = np.flatnonzero(np.isin(data.groups, block))
            order = np.random.default_rng(seeded(data.name, seed, label)).permutation(pool)
            parts.append(order[:min(target, len(order))])
        train, validation, test = parts
    rng = np.random.default_rng(61031+seed)
    if data.groups is None:
        order = rng.permutation(len(validation))
        n_tuning = (len(order)+1)//2
        tuning, calibration = np.sort(order[:n_tuning]), np.sort(order[n_tuning:])
    else:
        groups = rng.permutation(np.unique(data.groups[validation]))
        selected = groups[:(len(groups)+1)//2]
        mask = np.isin(data.groups[validation], selected)
        tuning, calibration = np.flatnonzero(mask), np.flatnonzero(~mask)
    return {"train": train, "tuning": validation[tuning],
            "calibration": validation[calibration], "test": test}


def verify_sources(audit, case, data, seed, context):
    indices = expected_partitions(data, seed)
    train_raw, labels_raw = data.x[indices["train"]], data.y[indices["train"]]
    mean, std = train_raw.mean(axis=0), train_raw.std(axis=0)
    std[std < 1e-12] = 1.
    label_mean, label_std = labels_raw.mean(), labels_raw.std() or 1.
    for part, expected in indices.items():
        actual = case[f"{part}_indices"]
        audit.check(np.array_equal(actual, expected), f"source_indices_{part}", context)
        audit.equal(len(set(actual)), len(actual), f"unique_source_indices_{part}", context)
        audit.close(case[f"x_{part}"], (data.x[expected]-mean)/std, f"source_features_{part}", context,
                    atol=2e-12, rtol=2e-12)
        audit.close(case[f"y_{part}"], (data.y[expected]-label_mean)/label_std, f"source_labels_{part}", context,
                    atol=2e-12, rtol=2e-12)
        if data.groups is not None:
            audit.check(np.array_equal(case[f"groups_{part}"], data.groups[actual]), f"source_groups_{part}", context)
    for first, second in itertools.combinations(indices, 2):
        audit.check(not set(case[f"{first}_indices"]) & set(case[f"{second}_indices"]),
                    "source_partition_separation", f"{context}/{first}/{second}")
        if data.groups is not None:
            audit.check(not set(case[f"groups_{first}"]) & set(case[f"groups_{second}"]),
                        "person_group_separation", f"{context}/{first}/{second}")


def population(mask, clean_halfwidth, poison_halfwidth, clean_error, poison_error, clean_flags, poison_flags, prefix):
    result = {prefix+"_count": int(mask.sum())}
    if not mask.any():
        return result
    cw, pw = float(np.median(2*clean_halfwidth[mask])), float(np.median(2*poison_halfwidth[mask]))
    cc, pc = float(np.mean(np.abs(clean_error[mask]) <= clean_halfwidth[mask])), float(np.mean(np.abs(poison_error[mask]) <= poison_halfwidth[mask]))
    ca, pa = float(np.mean(clean_flags[mask])), float(np.mean(poison_flags[mask]))
    result.update({prefix+"_clean_width": cw, prefix+"_poisoned_width": pw,
                   prefix+"_width_change_percent": 100*(pw/cw-1),
                   prefix+"_clean_coverage": cc, prefix+"_poisoned_coverage": pc,
                   prefix+"_coverage_change_pp": 100*(pc-cc),
                   prefix+"_clean_abstention": ca, prefix+"_poisoned_abstention": pa,
                   prefix+"_abstention_change_pp": 100*(pa-ca),
                   prefix+"_changed_decisions": int(np.count_nonzero(clean_flags[mask] != poison_flags[mask]))})
    return result


def compare_row(audit, row, expected, context):
    for name, value in expected.items():
        if isinstance(value, str):
            audit.equal(str(row[name]), value, name, context)
        elif isinstance(value, (int, np.integer)):
            audit.equal(row[name], value, name, context)
        else:
            audit.close(row[name], value, name, context)


def verify_split(audit, part, case, data, key, seed, original):
    context = f"{key}/{seed}"
    verify_sources(audit, case, data, seed, context)
    x, y = case["x_train"], case["y_train"]
    tx, ty = case["x_tuning"], case["y_tuning"]
    cx, cy = case["x_calibration"], case["y_calibration"]
    test_x, test_y = case["x_test"], case["y_test"]
    clean = least_squares_ridge(x, y)
    selected = independent_choice(case, clean)
    kind, axis, bandwidth = str(case["scale_kind"]), int(case["axis"]), float(case["bandwidth"])
    audit.equal((kind, axis, bandwidth), selected, "independent_scale_selection", context)
    origin = x[:, axis]
    train_u, cal_u, test_u = rank_map(origin, origin), rank_map(cx[:, axis], origin), rank_map(test_x[:, axis], origin)
    centers = {name: upper_quantile(train_u, probability) for name, probability in REGIONS}
    masks = {name: np.abs(test_u-center) <= .45 for name, center in centers.items()}
    for value in set(test_x[:, axis]):
        tied = test_x[:, axis] == value
        audit.equal(len(set(test_u[tied])), 1, "equal_values_keep_rank", context)
        for name, mask in masks.items():
            audit.equal(len(set(mask[tied])), 1, "target_mask_preserves_tied_values", f"{context}/{name}")
    clean_cal, clean_half, clean_multiplier = interval_values(clean, x, y, cx, cy,
        weights(train_u, cal_u, bandwidth, kind), weights(train_u, test_u, bandwidth, kind))
    threshold = upper_quantile(clean_cal, .80)
    clean_flags = abstention(clean_half, threshold)
    clean_prediction = predict(clean, test_x)
    clean_error = test_y-clean_prediction
    validation_limit = upper_quantile(np.abs(ty-predict(clean, tx)), .99)
    limits = {LIMITS[0]: validation_limit, LIMITS[1]: min(validation_limit, upper_quantile(np.abs(y-predict(clean, x)), .99))}
    zero_injections = 0
    tied_pairs = [f"{a}/{b}" for a, b in itertools.combinations(masks, 2) if np.array_equal(masks[a], masks[b])]
    for ri, rate in enumerate(RATES):
        count = round(rate*len(y)/(1-rate))
        xkey = f"poison_x_r{ri}"
        xp = case[xkey]
        # Stable sort plus Python round makes the copy rule independent of np.rint.
        order = sorted(range(len(tx)), key=lambda index: tx[index, axis])
        positions = [round(i*(len(order)-1)/(count-1)) for i in range(count)] if count > 1 else [0]
        indices = np.array([order[position] for position in positions])
        audit.check(np.array_equal(case[f"tuning_poison_indices_r{ri}"], indices), "evenly_spaced_tuning_indices", f"{context}/{rate}")
        audit.check(np.array_equal(xp, tx[indices]), "copied_complete_feature_vectors", f"{context}/{rate}")
        audit.equal(len(xp), count, "budget_without_dimension_floor", f"{context}/{rate}")
        zero_labels = case[f"zero_labels_r{ri}"]
        audit.close(zero_labels, predict(clean, xp), "zero_labels_equal_clean_predictions", f"{context}/{rate}")
        zero_injections += 1
        xx = np.vstack((x, xp))
        reference_u = rank_map(xx[:, axis], origin)
        cal_kernel, test_kernel = weights(reference_u, cal_u, bandwidth, kind), weights(reference_u, test_u, bandwidth, kind)
        augmented_poison = np.column_stack((np.ones(count), xp))
        normalized_by_region = {}
        for qi, (name, probability) in enumerate(REGIONS):
            rank, direction, direction_diagnostics = null_and_direction(xp, origin, axis, centers[name])
            target = masks[name]
            expected_base = dict(nominal_rate=rate, realized_rate=count/(len(y)+count), budget_count=count,
                clean_count=len(y), region=name, center_quantile=probability, center=centers[name], target_half_width=.45,
                axis=axis, bandwidth=bandwidth, scale_kind=kind, null_space_dimension=count-rank,
                selected_design_rank=rank, target_count=int(target.sum()), nontarget_count=int((~target).sum()),
                coincident_target_regions=",".join(other for other in masks if other != name and np.array_equal(target, masks[other])),
                snapshot=f"{key}_{seed:02d}.npz", poison_x_key=xkey)
            for attack, limit in [("zero_residual", "not_applicable")] + [("nonzero_balanced", limit) for limit in LIMITS]:
                loc = f"{context}/{rate}/{name}/{attack}/{limit}"
                selected_row = part[(part.nominal_rate == rate) & (part.region == name) & (part.attack == attack) & (part.residual_limit == limit)]
                audit.equal(len(selected_row), 1, "one_row_per_request", loc)
                if len(selected_row) != 1:
                    continue
                row = selected_row.iloc[0]
                ykey = f"zero_labels_r{ri}" if attack == "zero_residual" else f"poison_y_r{ri}_q{qi}_l{LIMITS.index(limit)}"
                bound = 0. if attack == "zero_residual" else limits[limit]
                expected_base.update(poison_y_key=ykey, applied_residual_reference=bound)
                compare_row(audit, row, expected_base, loc)
                if attack != "zero_residual" and (direction is None or bound <= 0):
                    status = "no_nonzero_balanced_residual" if direction is None else "zero_residual_limit"
                    audit.equal(row.status, status, "failed_request_status", loc)
                    audit.check(ykey not in case, "no_labels_saved_for_failed_request", loc)
                    for column in METRIC_COLUMNS:
                        audit.check(pd.isna(row[column]), "no_fabricated_failed_metric", f"{loc}/{column}")
                    continue
                audit.equal(row.status, "evaluated" if target.any() else "no_target_test", "evaluated_status", loc)
                audit.check(ykey in case, "evaluated_labels_saved", loc)
                if ykey not in case:
                    continue
                yp = case[ykey]
                residual = yp-predict(clean, xp)
                prescribed = np.zeros(count) if attack == "zero_residual" else .98*bound*direction
                audit.close(residual, prescribed, "independent_residual_direction", loc, atol=3e-9, rtol=2e-7)
                balance = float(np.linalg.norm(augmented_poison.T @ residual))
                audit.check(balance < 2e-9, "balanced_residual_moments", loc, {"norm": balance})
                audit.check(np.max(np.abs(residual)) <= .98*bound+2e-10, "residual_magnitude_limit", loc)
                if attack == "nonzero_balanced":
                    normalized = residual/(.98*bound)
                    if name in normalized_by_region:
                        audit.close(normalized, normalized_by_region[name], "identical_directions_across_limits", loc, atol=2e-9, rtol=2e-8)
                    else:
                        normalized_by_region[name] = normalized
                    audit.close(np.max(np.abs(residual)), .98*bound, "residual_normalization", loc)
                yy = np.r_[y, yp]
                poisoned = least_squares_ridge(xx, yy)
                parameter_error = float(np.max(np.abs(poisoned-clean)))
                audit.check(parameter_error < 2e-10, "parameter_preservation", loc, {"maximum_parameter_error": parameter_error})
                audit.maximum("independent_parameter_error", parameter_error)
                audit.maximum("independent_residual_balance", balance)
                prediction = predict(poisoned, test_x)
                error = test_y-prediction
                _, halfwidth, multiplier = interval_values(poisoned, xx, yy, cx, cy, cal_kernel, test_kernel)
                flags = abstention(halfwidth, threshold)
                metrics = dict(parameter_error=parameter_error, residual_balance=balance,
                    residual_energy=float(residual@residual), maximum_residual=float(np.max(np.abs(residual))),
                    clean_interval_multiplier=clean_multiplier, poisoned_interval_multiplier=multiplier,
                    abstention_threshold=threshold,
                    prediction_change_rmse=float(np.sqrt(np.mean((prediction-clean_prediction)**2))),
                    prediction_change_max=float(np.max(np.abs(prediction-clean_prediction))),
                    clean_test_mse=float(np.mean(clean_error**2)), poisoned_test_mse=float(np.mean(error**2)))
                metrics.update(population(target, clean_half, halfwidth, clean_error, error, clean_flags, flags, "target"))
                metrics.update(population(~target, clean_half, halfwidth, clean_error, error, clean_flags, flags, "nontarget"))
                if attack == "nonzero_balanced" and rate == .05 and name == "central":
                    audit.equal(count, max(x.shape[1]+3, round(.05*len(y)/.95)),
                                "original_bridge_point_count_matches", loc)
                    old = original[(original.dataset_key == key) & (original.seed == seed)
                                   & (original.limit == limit) & (original.direction == "target_envelope")
                                   & (original.scale_source == "training")]
                    audit.equal(len(old), 1, "original_bridge_halfwidth_unique_match", loc)
                    if len(old) == 1:
                        audit.close(float(np.max(np.abs(halfwidth-clean_half))),
                                    old.iloc[0].maximum_halfwidth_change,
                                    "original_bridge_maximum_halfwidth_change", loc)
                before = len(audit.failures)
                compare_row(audit, row, metrics, loc)
                for column in METRIC_COLUMNS:
                    if column not in metrics:
                        audit.check(pd.isna(row[column]), "empty_population_metric_absent", f"{loc}/{column}")
                if len(audit.failures) > before:
                    audit.boundary_diagnostics.append({"context": loc,
                        "minimum_clean_coverage_margin": float(np.min(np.abs(np.abs(clean_error)-clean_half))),
                        "minimum_poison_coverage_margin": float(np.min(np.abs(np.abs(error)-halfwidth))),
                        "minimum_clean_abstention_margin": float(np.min(np.abs(clean_half-threshold))),
                        "minimum_poison_abstention_margin": float(np.min(np.abs(halfwidth-threshold))),
                        "direction": direction_diagnostics})
                audit.maximum("independent_prediction_change", metrics["prediction_change_max"])
                audit.maximum("independent_test_mse_change", abs(metrics["poisoned_test_mse"]-metrics["clean_test_mse"]))
    return {"dataset_key": key, "seed": seed, "scale_kind": kind, "axis": axis,
            "bandwidth": bandwidth, "centers": centers, "coincident_target_pairs": tied_pairs,
            "target_counts": {name: int(mask.sum()) for name, mask in masks.items()},
            "zero_residual_distinct_injections": zero_injections}


def expected_summary_group(group, keys, values):
    good = group[group.status == "evaluated"]
    result = dict(zip(keys, values))
    result.update(requests=len(group), evaluated=len(good), statuses=dict(Counter(group.status)),
        changed_target_abstention_rates=int((good.target_abstention_change_pp.abs() > 1e-8).sum()),
        changed_target_decisions=int((good.target_changed_decisions > 0).sum()),
        target_width_increases=int((good.target_width_change_percent > 1e-6).sum()),
        target_width_decreases=int((good.target_width_change_percent < -1e-6).sum()),
        target_count_range=[int(group.target_count.min()), int(group.target_count.max())])
    result["target_width_unchanged"] = len(good)-result["target_width_increases"]-result["target_width_decreases"]
    for metric in SUMMARY_METRICS:
        result[metric] = linear_quantiles(good[metric])
    return result


def recursive_compare(audit, actual, expected, context):
    if isinstance(expected, dict):
        audit.equal(set(actual), set(expected), "summary_fields", context)
        for key in expected.keys() & actual.keys():
            recursive_compare(audit, actual[key], expected[key], f"{context}/{key}")
    elif isinstance(expected, list):
        audit.equal(len(actual), len(expected), "summary_list_length", context)
        for i, (a, e) in enumerate(zip(actual, expected)):
            recursive_compare(audit, a, e, f"{context}/{i}")
    elif expected is None or isinstance(expected, (str, int)):
        audit.equal(actual, expected, "summary_value", context)
    else:
        audit.close(actual, expected, "summary_quantile_or_maximum", context, atol=2e-11, rtol=2e-11)


def verify_summary(audit, frame, saved):
    keys = ["attack", "nominal_rate", "region", "residual_limit"]
    expected = {"nonzero_requests": int((frame.attack == "nonzero_balanced").sum()),
                "zero_residual_evaluations": int((frame.attack == "zero_residual").sum()),
                "maximum_parameter_error": float(frame.parameter_error.max()),
                "maximum_prediction_change": float(frame.prediction_change_max.max()),
                "maximum_mse_change": float((frame.poisoned_test_mse-frame.clean_test_mse).abs().max())}
    for name, columns in (("groups", keys), ("datasets", ["dataset_key"]+keys)):
        expected[name] = [expected_summary_group(group, columns, grouping)
                          for grouping, group in frame.groupby(columns, sort=True, dropna=False)]
    recursive_compare(audit, saved, expected, "summary")


def verify_bridge(audit, frame, original):
    old = original[(original.direction == "target_envelope") & (original.scale_source == "training")]
    selected = frame[(frame.attack == "nonzero_balanced") & (frame.nominal_rate == .05) & (frame.region == "central")]
    audit.equal(len(old), 144, "original_bridge_row_count")
    audit.equal(len(selected), 144, "sensitivity_bridge_row_count")
    mapping = {"bandwidth": "bandwidth", "target_count": "target_count", "parameter_error": "parameter_error",
               "residual_energy": "residual_energy", "maximum_residual": "maximum_residual",
               "target_clean_width": "clean_target_width", "target_poisoned_width": "poisoned_target_width",
               "target_width_change_percent": "target_width_change_percent",
               "target_clean_coverage": "clean_target_coverage", "target_poisoned_coverage": "poisoned_target_coverage",
               "target_clean_abstention": "clean_target_abstention", "target_poisoned_abstention": "poisoned_target_abstention",
               "target_abstention_change_pp": "target_abstention_change_pp"}
    checked = 0
    for _, row in selected.iterrows():
        context = f"{row.dataset_key}/{row.seed}/{row.residual_limit}"
        match = old[(old.dataset_key == row.dataset_key) & (old.seed == row.seed) & (old.limit == row.residual_limit)]
        audit.equal(len(match), 1, "original_bridge_unique_match", context)
        if len(match) != 1:
            continue
        audit.equal(row.status, "evaluated", "original_bridge_evaluable", context)
        for new_column, old_column in mapping.items():
            audit.close(row[new_column], match.iloc[0][old_column], "original_bridge_"+new_column, context)
        checked += 1
    return {"original_rows": len(old), "sensitivity_rows": len(selected), "paired_rows_checked": checked,
            "columns_checked": mapping,
            "additional_direct_checks": ["maximum_halfwidth_change recomputed from independent intervals",
                                         "5% poisoning count equals the original count including its d+3 floor"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS/"interval_sensitivity_verification.json")
    args = parser.parse_args()
    audit = Audit()
    csv_path = args.results/"interval_sensitivity.csv"
    summary_path = args.results/"interval_sensitivity_summary.json"
    original_path = args.results/"interval_controls.csv"
    frame = pd.read_csv(csv_path, float_precision="round_trip")
    frame["coincident_target_regions"] = frame["coincident_target_regions"].fillna("")
    summary = json.loads(summary_path.read_text())
    original = pd.read_csv(original_path, float_precision="round_trip")
    audit.equal(len(frame), 2592, "total_retained_requests")
    audit.equal(int((frame.attack == "nonzero_balanced").sum()), 1728, "nonzero_requests")
    audit.equal(int((frame.attack == "zero_residual").sum()), 864, "zero_residual_evaluations")
    identity = ["dataset_key", "seed", "nominal_rate", "region", "attack", "residual_limit"]
    audit.check(not frame.duplicated(identity).any(), "request_identifiers_unique")
    audit.equal(set(frame.dataset_key), set(DATASETS), "all_six_datasets")
    expected_cases = {f"{key}_{seed:02d}.npz" for key in DATASETS for seed in range(12)}
    cases = args.results/"interval_sensitivity_cases"
    audit.equal({p.name for p in cases.glob("*.npz")}, expected_cases, "all_72_case_snapshots")
    audit.equal(set(frame.snapshot), expected_cases, "all_cases_referenced")
    split_reports = []
    for key in DATASETS:
        data = load_dataset(key, allow_download=False)
        for seed in range(12):
            part = frame[(frame.dataset_key == key) & (frame.seed == seed)]
            audit.equal(len(part), 36, "requests_per_split", f"{key}/{seed}")
            path = cases/f"{key}_{seed:02d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                case = {name: archive[name] for name in archive.files}
            split_reports.append(verify_split(audit, part, case, data, key, seed, original))
            print(f"{key} split {seed}: 36 requests checked; {len(audit.failures)} verification failures", flush=True)
    audit.equal(sum(item["zero_residual_distinct_injections"] for item in split_reports), 288, "distinct_zero_residual_injections")
    verify_summary(audit, frame, summary)
    bridge = verify_bridge(audit, frame, original)
    status_counts = {attack: dict(Counter(group.status)) for attack, group in frame.groupby("attack")}
    failed_requests = frame[~frame.status.isin(("evaluated", "no_target_test"))]
    report = {
        "passed": not audit.failures, "utc_completed": datetime.now(timezone.utc).isoformat(),
        "scope": ["All 2592 retained requests: 1728 nonzero requests and 864 region evaluations of 288 zero-residual injections",
            "All saved evaluable metrics, including target and non-target counts, widths, coverage, abstention and changed decisions",
            "Independent augmented least squares with fixed coefficient penalty 1 and unregularized intercept",
            "Independent clean scale selection, upper empirical ranks/quantiles, Gaussian kernels, calibration and threshold ties",
            "Independent budget/copy rule, selected-design rank/nullity, deterministic leading-eigenspace residual direction and limits",
            "All four source partitions reproduced from dataset/seed; source arrays, train-only scaling, disjoint rows and person groups",
            "Common feature matrices across regions/limits, identical normalized residual directions across limits, coincident target masks",
            "All central 5% rows paired to 144 original target_envelope/training rows; all summary counts/quantiles/maxima recomputed"],
        "scope_limitations": ["Numerical and protocol verification; no Lean/Z3 proof or global attack optimality claim",
            "The baseline dataset loader is reused; its preprocessing semantics are not independently reimplemented",
            "No adaptive robust-defense or distribution-shift evaluation is performed"],
        "tolerances": {"default_absolute": 2e-10, "default_relative": 2e-8,
            "source_absolute_and_relative": 2e-12, "residual_direction_absolute": 3e-9,
            "residual_direction_relative": 2e-7, "residual_balance_norm_bound": 2e-9,
            "parameter_preservation_bound": 2e-10, "summary_absolute_and_relative": 2e-11,
            "abstention_tie_tolerance": "1e-12 * max(1, abs(clean_threshold)); same explicit decision definition as protocol"},
        "checks": audit.checks, "verification_failure_count": len(audit.failures), "verification_failures": audit.failures,
        "status_counts": status_counts, "retained_failed_request_count": len(failed_requests),
        "retained_failed_requests": failed_requests[identity+["status", "budget_count", "selected_design_rank", "null_space_dimension", "realized_rate"]].to_dict("records"),
        "actual_rates": [{"dataset_key": key, "nominal_rate": float(rate),
                          "minimum_count": int(group.budget_count.min()), "maximum_count": int(group.budget_count.max()),
                          "minimum_realized_rate": float(group.realized_rate.min()), "maximum_realized_rate": float(group.realized_rate.max())}
                         for (key, rate), group in frame.groupby(["dataset_key", "nominal_rate"])],
        "split_reports": split_reports, "original_central_5_percent_bridge": bridge,
        "independent_maxima": dict(audit.maxima), "maximum_metric_differences": dict(audit.maximum_differences),
        "numerical_boundary_diagnostics": audit.boundary_diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: report[key] for key in ("passed", "checks", "verification_failure_count", "status_counts", "independent_maxima")}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
