"""Compare one-point and five-point budgets without using test samples in design.

Run from the revision folder with the same Python environment as the original
experiments. All candidates, failure statuses and independent-refit checks are
saved. See PROTOCOL.md for the finite search and its limitations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize

REVISION = Path(__file__).resolve().parents[1]
from baseline.targeted_bound import (
    TARGET_FEATURES, REQUESTS, features, ridge, design_attacks,
    prediction_ratio, span_basis,
)
from baseline.real_world_datasets import load_dataset
from baseline.regression_utils import make_split
from baseline.residual_scale import trusted_partitions


def design_five(phi, y, tuning, target, one, seed):
    """Select an attack with at most five points using validation features only.

    For fixed poisoning rows Z, the parameter change is linear in their labels.
    SLSQP optimizes those labels. Its quadratic equality is nonconvex; only
    verified feasible candidates can replace the existing solution.
    """
    eta = one["requested_change"]
    w, b = ridge(phi, y)
    lo, hi = float(y.min()), float(y.max())
    best = None
    if one["design_feasible"]:
        best = (one["tuning_nontarget_change"],
                np.array([one["candidate_index"]]),
                np.array([one["poison_label"]]), "one_point_fallback")
    if not target.any() or target.all():
        return best
    directions = b @ phi.T
    predicted = tuning @ directions
    dt = np.sqrt(np.mean(predicted[target] ** 2, axis=0))
    do = np.sqrt(np.mean(predicted[~target] ** 2, axis=0))
    signs = np.where(np.mean(predicted[target], axis=0) < 0, -1.0, 1.0)
    gamma = np.divide(eta * signs, dt, out=np.zeros_like(dt), where=dt > 1e-14)
    clean = phi @ w
    leverage = np.einsum("ij,ji->i", phi, directions)
    repeated_labels = clean + gamma * (0.2 + leverage)
    valid = (dt > 1e-14) & (repeated_labels >= lo) & (repeated_labels <= hi)
    scores = np.where(valid, np.abs(gamma) * do, np.inf)
    anchors = list(np.argsort(scores, kind="stable")[:2])
    if one["design_feasible"]:
        anchors.append(one["candidate_index"])
    anchors = list(dict.fromkeys(i for i in anchors if dt[i] > 1e-14))
    rng = np.random.default_rng(seed)
    candidates = []
    # Search all repeated-feature directions before optimizing mixed groups.
    if valid.any():
        index = int(np.argmin(scores))
        candidate = (float(scores[index]), np.repeat(index, 5),
                     np.repeat(repeated_labels[index], 5), "repeated_feature")
        if best is None or candidate[0] < best[0]:
            best = candidate
    for anchor in anchors:
        for copies in (1, 2, 4):
            for _ in range(2):
                pool = np.delete(np.arange(len(phi)), anchor)
                other = rng.choice(pool, 5 - copies, replace=False)
                ids = np.r_[np.repeat(anchor, copies), other]
                z = phi[ids]
                delta = gamma[anchor] * directions[:, anchor]
                labels = z @ (w + delta)
                labels[:copies] += gamma[anchor] / copies
                if np.all(labels >= lo) and np.all(labels <= hi):
                    candidates.append((ids, labels))

    a = phi.T @ phi + np.eye(phi.shape[1])
    for ids, initial in candidates:
        z = phi[ids]
        k = linalg.solve(a + z.T @ z, z.T, assume_a="pos")
        clean_z = z @ w
        t = tuning[target] @ k / np.sqrt(target.sum()) / eta
        o = tuning[~target] @ k / np.sqrt((~target).sum()) / eta
        ht, ho = t.T @ t, o.T @ o
        mean = np.mean(tuning[target] @ k, axis=0) / eta
        def loss(labels):
            r = labels - clean_z
            return float(r @ ho @ r)
        def jac(labels):
            return 2 * ho @ (labels - clean_z)
        constraints = [
            {"type": "eq", "fun": lambda p: float((p-clean_z) @ ht @ (p-clean_z)-1),
             "jac": lambda p: 2 * ht @ (p-clean_z)},
            {"type": "ineq", "fun": lambda p: float(mean @ (p-clean_z)),
             "jac": lambda p: mean},
        ]
        result = optimize.minimize(loss, initial, jac=jac, method="SLSQP",
                                   bounds=[(lo, hi)] * len(ids), constraints=constraints,
                                   options={"ftol": 1e-11, "maxiter": 250})
        # A failed local solve cannot discard its feasible starting point.
        for labels, name in [(initial, "mixed_initial"), (result.x, "mixed_optimized")]:
            if not np.all(np.isfinite(labels)):
                continue
            if np.min(labels) < lo-1e-10 or np.max(labels) > hi+1e-10:
                continue
            if abs(constraints[0]["fun"](labels)) > 1e-8:
                continue
            if constraints[1]["fun"](labels) < -1e-9:
                continue
            score = eta * np.sqrt(max(loss(labels), 0))
            if best is None or score < best[0]-1e-12:
                best = (float(score), ids.copy(), labels.copy(), name)
    return best


def run_split(key, seed):
    data = load_dataset(key)
    split = make_split(data, seed)
    tuning_ids, _ = trusted_partitions(split, seed)
    axis = data.feature_names.index(TARGET_FEATURES[key])
    phi = features(split.x_train)
    tuning = features(split.x_validation[tuning_ids])
    designs = design_attacks(split.x_train, split.y_train,
                             split.x_validation[tuning_ids], axis)
    w, b = ridge(phi, split.y_train)
    threshold = designs[0]["target_threshold"]
    target_tuning = split.x_validation[tuning_ids, axis] >= threshold
    # Test data enter after the designs for both budgets are fixed.
    selections = []
    for request_index, one in enumerate(designs):
        candidate = None if not one["design_feasible"] else (
            one["tuning_nontarget_change"], np.array([one["candidate_index"]]),
            np.array([one["poison_label"]]), "one_point_search")
        selections.append((1, one, candidate))
        five = design_five(phi, split.y_train, tuning, target_tuning, one,
                           91307 + 101*seed + request_index)
        selections.append((5, one, five))
    test = features(split.x_test)
    target = split.x_test[:, axis] >= threshold
    rho = None
    if target.any() and (~target).any():
        rho, _, _ = prediction_ratio(b, span_basis(phi), test[target], test[~target])
    rows = []
    for budget, design, candidate in selections:
        row = dict(dataset_key=key, seed=seed, max_points=budget,
                   requested_change=design["requested_change"], target_threshold=threshold,
                   target_tuning_count=int(target_tuning.sum()),
                   target_test_count=int(target.sum()), rho_star=rho,
                   status="unattainable_search" if candidate is None else "selected")
        if not target_tuning.any() or target_tuning.all():
            row["status"] = "empty_tuning_group"
        if candidate is None:
            rows.append(row)
            continue
        score, ids, labels, method = candidate
        z = phi[ids]
        augmented = np.vstack([phi, z, np.eye(phi.shape[1])])
        full_labels = np.r_[split.y_train, labels, np.zeros(phi.shape[1])]
        wp = linalg.lstsq(augmented, full_labels, lapack_driver="gelsd")[0]
        delta = wp - w
        a = phi.T @ phi + np.eye(phi.shape[1])
        identity_error = float(np.linalg.norm(a @ delta-z.T @ (labels-z @ wp)))
        assert identity_error < 2e-8
        assert len(ids) <= budget
        assert labels.min() >= split.y_train.min()-1e-10
        assert labels.max() <= split.y_train.max()+1e-10
        d_tuning = tuning @ delta
        dt = float(np.sqrt(np.mean(d_tuning[target_tuning]**2)))
        do = float(np.sqrt(np.mean(d_tuning[~target_tuning]**2)))
        np.testing.assert_allclose(dt, design["requested_change"], rtol=2e-7, atol=2e-10)
        np.testing.assert_allclose(do, score, rtol=2e-7, atol=2e-10)
        row.update(points_used=len(ids), method=method, candidate_indices=json.dumps(ids.tolist()),
                   poison_labels=json.dumps(labels.tolist()),
                   tuning_target_change=dt, tuning_nontarget_change=do,
                   normal_equation_error=identity_error)
        if not target.any() or target.all():
            row["status"] = "empty_test_group"
        else:
            change = test @ delta
            dt = float(np.sqrt(np.mean(change[target]**2)))
            do = float(np.sqrt(np.mean(change[~target]**2)))
            lower = dt/rho if rho and np.isfinite(rho) else 0.0
            assert do+2e-9 >= lower
            row.update(status="ok", target_prediction_change=dt, nontarget_prediction_change=do,
                       nontarget_lower_bound=lower, bound_gap_ratio=do/lower if lower>0 else None,
                       nontarget_over_target=do/dt if dt>0 else None)
        rows.append(row)
    return rows


def quantiles(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return None if len(values)==0 else dict(zip(("min","q25","median","q75","max"),
                                               map(float,np.quantile(values,[0,.25,.5,.75,1]))))


def summarize(frame):
    output = {"rows": len(frame), "budgets": {}, "paired": {}, "datasets": {}}
    for budget, group in frame.groupby("max_points"):
        good = group[group.status=="ok"]
        output["budgets"][str(budget)] = {
            "statuses": {s:int(n) for s,n in group.status.value_counts().items()},
            "points_used": {str(k):int(n) for k,n in good.points_used.value_counts().items()},
            "bound_gap_ratio": quantiles(good.bound_gap_ratio),
            "nontarget_over_target": quantiles(good.nontarget_over_target)}
    one = frame[frame.max_points==1]
    five = frame[frame.max_points==5]
    paired = one.merge(five,on=["dataset_key","seed","requested_change"],suffixes=("_one","_five"))
    ok = paired[(paired.status_one=="ok") & (paired.status_five=="ok")].copy()
    ok["validation_reduction_percent"] = 100*(1-ok.tuning_nontarget_change_five/ok.tuning_nontarget_change_one)
    ok["test_ratio_reduction_percent"] = 100*(1-ok.nontarget_over_target_five/ok.nontarget_over_target_one)
    assert (ok.validation_reduction_percent >= -1e-6).all()
    output["paired"] = {"count":len(ok),
        "validation_improved":int((ok.validation_reduction_percent>1e-5).sum()),
        "test_ratio_improved":int((ok.test_ratio_reduction_percent>1e-5).sum()),
        "validation_reduction_percent":quantiles(ok.validation_reduction_percent),
        "test_ratio_reduction_percent":quantiles(ok.test_ratio_reduction_percent)}
    for key, group in ok.groupby("dataset_key"):
        output["datasets"][key] = {"paired":len(group),
            "test_ratio_reduction_percent":quantiles(group.test_ratio_reduction_percent),
            "one_gap":quantiles(group.bound_gap_ratio_one),
            "five_gap":quantiles(group.bound_gap_ratio_five)}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(TARGET_FEATURES))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--output", type=Path, default=REVISION/"experiments/results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.datasets:
        for seed in range(args.seeds):
            rows.extend(run_split(key,seed))
            print(f"{key} split {seed}: checked", flush=True)
        pd.DataFrame(rows).to_csv(args.output/"injection_budgets.csv",index=False)
    frame = pd.DataFrame(rows)
    result = summarize(frame)
    (args.output/"injection_budgets_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["paired"],indent=2))


if __name__ == "__main__":
    main()
