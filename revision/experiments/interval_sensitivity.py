"""Vary the poisoning rate and target location in the existing interval attack.

Run from this directory. The protocol is fixed in PROTOCOL.md. Poisoning
design receives only clean training and trusted tuning data. Every request,
including a selected design without a nonzero balanced residual, is saved.
Separate fitted-label injections measure the zero-residual control.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg

from baseline.real_world_assumption import (
    DATASET_KEYS, VALIDATION_SCALE_REFERENCE, CONSERVATIVE_SCALE_REFERENCE,
    _canonical_residual_direction, _abstention_flags,
)
from baseline.real_world_datasets import load_dataset
from baseline.regression_utils import fit_ridge, make_split
from baseline.residual_scale import (
    rank_coordinate, residual_scale, select_scale, trusted_partitions,
)

OUTPUT = Path(__file__).resolve().parent / "results"
RATES = (0.01, 0.025, 0.05, 0.10)
CENTERS = (("lower", 0.25), ("central", 0.50), ("upper", 0.75))
LIMITS = (VALIDATION_SCALE_REFERENCE, CONSERVATIVE_SCALE_REFERENCE)
HALF_WIDTH = 0.45


def empirical_quantile(values, probability):
    return float(np.quantile(values, probability, method="higher"))


def copied_features(tuning_x, axis, count):
    """Use exactly the original order-statistic selection, without a count floor."""
    order = np.argsort(tuning_x[:, axis], kind="mergesort")
    positions = np.rint(np.linspace(0, len(order) - 1, count)).astype(int)
    indices = order[positions]
    return tuning_x[indices].copy(), indices


def balanced_direction(poison_x, training_axis, axis, center):
    """Return the original residual-energy direction for this target center."""
    augmented = np.column_stack([np.ones(len(poison_x)), poison_x])
    null = linalg.null_space(augmented.T)
    dimension = null.shape[1]
    if dimension == 0:
        return None, dimension
    u = rank_coordinate(poison_x[:, axis], training_axis) - center
    envelope = 0.08 + 0.92 * np.cos(0.5 * np.pi * np.clip(u, -1, 1))**2
    direction = _canonical_residual_direction(null, envelope)
    return direction / max(float(np.max(np.abs(direction))), 1e-12), dimension


def calibrated_intervals(model, reference_x, reference_y, calibration_x,
                         calibration_y, test_x, training_axis, choice):
    """Refit the scale and recalibrate with the selected feature/bandwidth fixed."""
    axis = choice.axis
    ur = rank_coordinate(reference_x[:, axis], training_axis)
    uc = rank_coordinate(calibration_x[:, axis], training_axis)
    ut = rank_coordinate(test_x[:, axis], training_axis)
    residual = reference_y - model.predict(reference_x)
    kwargs = dict(bandwidth=choice.bandwidth, constant=choice.kind == "constant")
    sc = residual_scale(ur, residual, uc, **kwargs)
    st = residual_scale(ur, residual, ut, **kwargs)
    rc = calibration_y - model.predict(calibration_x)
    multiplier = empirical_quantile(np.abs(rc) / sc, 0.90)
    return multiplier * sc, multiplier * st, multiplier


def population_metrics(mask, clean_halfwidth, poisoned_halfwidth, clean_error,
                       poisoned_error, clean_flags, poisoned_flags, prefix):
    if not mask.any():
        return {prefix + "_count": 0}
    clean_width = float(np.median(2 * clean_halfwidth[mask]))
    poisoned_width = float(np.median(2 * poisoned_halfwidth[mask]))
    clean_coverage = float(np.mean(np.abs(clean_error[mask]) <= clean_halfwidth[mask]))
    poison_coverage = float(np.mean(np.abs(poisoned_error[mask]) <= poisoned_halfwidth[mask]))
    clean_abstention = float(np.mean(clean_flags[mask]))
    poison_abstention = float(np.mean(poisoned_flags[mask]))
    return {
        prefix + "_count": int(mask.sum()),
        prefix + "_clean_width": clean_width,
        prefix + "_poisoned_width": poisoned_width,
        prefix + "_width_change_percent": 100 * (poisoned_width / clean_width - 1),
        prefix + "_clean_coverage": clean_coverage,
        prefix + "_poisoned_coverage": poison_coverage,
        prefix + "_coverage_change_pp": 100 * (poison_coverage - clean_coverage),
        prefix + "_clean_abstention": clean_abstention,
        prefix + "_poisoned_abstention": poison_abstention,
        prefix + "_abstention_change_pp": 100 * (poison_abstention - clean_abstention),
        prefix + "_changed_decisions": int(np.count_nonzero(clean_flags[mask] != poisoned_flags[mask])),
    }


def run_split(key, seed, data):
    split = make_split(data, seed)
    tuning, calibration = trusted_partitions(split, seed)
    clean = fit_ridge(split.x_train, split.y_train, len(split.y_train))
    choice = select_scale(split, tuning)
    tx, ty = split.x_validation[tuning], split.y_validation[tuning]
    cx, cy = split.x_validation[calibration], split.y_validation[calibration]
    training_axis = split.x_train[:, choice.axis]
    train_u = rank_coordinate(training_axis, training_axis)
    test_u = rank_coordinate(split.x_test[:, choice.axis], training_axis)
    centers = {name: empirical_quantile(train_u, probability) for name, probability in CENTERS}
    masks = {name: np.abs(test_u - center) <= HALF_WIDTH for name, center in centers.items()}
    bounds = {
        VALIDATION_SCALE_REFERENCE: empirical_quantile(np.abs(ty - clean.predict(tx)), .99),
        CONSERVATIVE_SCALE_REFERENCE: min(
            empirical_quantile(np.abs(ty - clean.predict(tx)), .99),
            empirical_quantile(np.abs(split.y_train - clean.predict(split.x_train)), .99)),
    }
    cc, ct, clean_multiplier = calibrated_intervals(
        clean, split.x_train, split.y_train, cx, cy, split.x_test, training_axis, choice)
    threshold = empirical_quantile(cc, .80)
    clean_flags = _abstention_flags(ct, threshold)
    clean_prediction = clean.predict(split.x_test)
    clean_error = split.y_test - clean_prediction
    snapshot_name = f"{key}_{seed:02d}.npz"
    snapshot = {
        "x_train": split.x_train, "y_train": split.y_train,
        "x_tuning": tx, "y_tuning": ty, "x_calibration": cx, "y_calibration": cy,
        "x_test": split.x_test, "y_test": split.y_test,
        "train_indices": split.train_indices,
        "tuning_indices": split.validation_indices[tuning],
        "calibration_indices": split.validation_indices[calibration],
        "test_indices": split.test_indices,
        "axis": np.array(choice.axis), "bandwidth": np.array(choice.bandwidth),
        "scale_kind": np.array(choice.kind),
    }
    if split.groups_train is not None:
        snapshot.update(groups_train=split.groups_train,
                        groups_tuning=split.groups_validation[tuning],
                        groups_calibration=split.groups_validation[calibration],
                        groups_test=split.groups_test)
    rows = []

    def evaluate(xp, yp, base, residual):
        xx = np.vstack([split.x_train, xp]); yy = np.r_[split.y_train, yp]
        poisoned = fit_ridge(xx, yy, len(split.y_train))
        error = max(abs(poisoned.intercept - clean.intercept),
                    float(np.max(np.abs(poisoned.coefficient - clean.coefficient))))
        balance = float(np.linalg.norm(np.column_stack([np.ones(len(xp)), xp]).T @ residual))
        assert error < 2e-10, (key, seed, base, error)
        assert balance < 2e-9, (key, seed, base, balance)
        pc, pt, pm = calibrated_intervals(
            poisoned, xx, yy, cx, cy, split.x_test, training_axis, choice)
        pp = poisoned.predict(split.x_test)
        pe = split.y_test - pp
        pf = _abstention_flags(pt, threshold)
        target = masks[base["region"]]
        result = dict(base, status="evaluated" if target.any() else "no_target_test",
            parameter_error=error, residual_balance=balance,
            residual_energy=float(residual @ residual),
            maximum_residual=float(np.max(np.abs(residual))),
            clean_interval_multiplier=clean_multiplier, poisoned_interval_multiplier=pm,
            abstention_threshold=threshold,
            prediction_change_rmse=float(np.sqrt(np.mean((pp - clean_prediction)**2))),
            prediction_change_max=float(np.max(np.abs(pp - clean_prediction))),
            clean_test_mse=float(np.mean(clean_error**2)),
            poisoned_test_mse=float(np.mean(pe**2)))
        result.update(population_metrics(target, ct, pt, clean_error, pe, clean_flags, pf, "target"))
        result.update(population_metrics(~target, ct, pt, clean_error, pe, clean_flags, pf, "nontarget"))
        return result

    for ri, rate in enumerate(RATES):
        count = int(round(rate * len(split.y_train) / (1 - rate)))
        assert count > 0
        xp, indices = copied_features(tx, choice.axis, count)
        xkey = f"poison_x_r{ri}"
        snapshot[xkey] = xp
        snapshot[f"tuning_poison_indices_r{ri}"] = indices
        zero_labels = clean.predict(xp)
        zero_key = f"zero_labels_r{ri}"
        snapshot[zero_key] = zero_labels
        for qi, (name, probability) in enumerate(CENTERS):
            direction, null_dim = balanced_direction(xp, training_axis, choice.axis, centers[name])
            base = dict(dataset_key=key, seed=seed, nominal_rate=rate,
                realized_rate=count / (len(split.y_train) + count), budget_count=count,
                clean_count=len(split.y_train), region=name, center_quantile=probability,
                center=centers[name], target_half_width=HALF_WIDTH,
                axis=choice.axis, bandwidth=choice.bandwidth, scale_kind=choice.kind,
                null_space_dimension=null_dim, selected_design_rank=count - null_dim,
                target_count=int(masks[name].sum()), nontarget_count=int((~masks[name]).sum()),
                coincident_target_regions=",".join(other for other in masks
                    if other != name and np.array_equal(masks[name], masks[other])),
                snapshot=snapshot_name, poison_x_key=xkey)
            zero_base = dict(base, attack="zero_residual", residual_limit="not_applicable",
                             applied_residual_reference=0., poison_y_key=zero_key)
            rows.append(evaluate(xp, zero_labels, zero_base, np.zeros(count)))
            for li, limit in enumerate(LIMITS):
                ykey = f"poison_y_r{ri}_q{qi}_l{li}"
                entry = dict(base, attack="nonzero_balanced", residual_limit=limit,
                             applied_residual_reference=bounds[limit], poison_y_key=ykey)
                if direction is None:
                    rows.append(dict(entry, status="no_nonzero_balanced_residual"))
                    continue
                if bounds[limit] <= 0:
                    rows.append(dict(entry, status="zero_residual_limit"))
                    continue
                residual = .98 * bounds[limit] * direction
                assert np.max(np.abs(residual)) <= .98 * bounds[limit] + 1e-10
                yp = zero_labels + residual
                snapshot[ykey] = yp
                rows.append(evaluate(xp, yp, entry, residual))
    np.savez_compressed(OUTPUT / "interval_sensitivity_cases" / snapshot_name, **snapshot)
    return rows


def summarize(frame, keys):
    metrics = ("target_width_change_percent", "target_coverage_change_pp",
               "target_abstention_change_pp", "nontarget_width_change_percent",
               "nontarget_abstention_change_pp", "residual_energy", "realized_rate")
    result = []
    for grouping, group in frame.groupby(keys, sort=True, dropna=False):
        if not isinstance(grouping, tuple): grouping = (grouping,)
        item = dict(zip(keys, grouping))
        good = group[group.status == "evaluated"]
        item.update(requests=len(group), evaluated=len(good), statuses=group.status.value_counts().to_dict())
        item["changed_target_abstention_rates"] = int((good.target_abstention_change_pp.abs() > 1e-8).sum())
        item["changed_target_decisions"] = int((good.target_changed_decisions > 0).sum())
        item["target_width_increases"] = int((good.target_width_change_percent > 1e-6).sum())
        item["target_width_decreases"] = int((good.target_width_change_percent < -1e-6).sum())
        item["target_width_unchanged"] = len(good) - item["target_width_increases"] - item["target_width_decreases"]
        item["target_count_range"] = [int(group.target_count.min()), int(group.target_count.max())]
        for metric in metrics:
            values = good[metric].dropna()
            item[metric] = (dict(zip(("min", "q25", "median", "q75", "max"),
                                 map(float, values.quantile([0, .25, .5, .75, 1])))) if len(values) else None)
        result.append(item)
    return result


def main():
    (OUTPUT / "interval_sensitivity_cases").mkdir(parents=True, exist_ok=True)
    rows = []
    for key in DATASET_KEYS:
        data = load_dataset(key)
        for seed in range(12):
            part = run_split(key, seed, data)
            rows.extend(part)
            good = sum(r["status"] == "evaluated" for r in part)
            print(f"{key} split {seed}: {len(part)} requests, {good} evaluated", flush=True)
        pd.DataFrame(rows).to_csv(OUTPUT / "interval_sensitivity.csv", index=False, float_format="%.17g")
    frame = pd.DataFrame(rows)
    assert len(frame) == 2592
    keys = ["attack", "nominal_rate", "region", "residual_limit"]
    summary = {
        "nonzero_requests": int((frame.attack == "nonzero_balanced").sum()),
        "zero_residual_evaluations": int((frame.attack == "zero_residual").sum()),
        "groups": summarize(frame, keys),
        "datasets": summarize(frame, ["dataset_key"] + keys),
        "maximum_parameter_error": float(frame.parameter_error.max()),
        "maximum_prediction_change": float(frame.prediction_change_max.max()),
        "maximum_mse_change": float((frame.poisoned_test_mse - frame.clean_test_mse).abs().max()),
    }
    (OUTPUT / "interval_sensitivity_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("groups", "datasets")}, indent=2))


if __name__ == "__main__":
    main()
