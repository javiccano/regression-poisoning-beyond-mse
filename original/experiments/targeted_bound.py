"""One-point targeted poisoning: held-out bound evaluation and separate MSE.

Attack selection uses training samples and the trusted tuning subset only.
The bound is evaluated afterwards on disjoint test samples. RMS prediction
change compares the poisoned predictor with the clean predictor; test MSE
compares predictions with test labels. The target features and requested
prediction changes are specified below.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg

from .real_world_datasets import load_dataset
from .regression_utils import make_split
from .residual_scale import trusted_partitions

TARGET_FEATURES = {"california": "MedInc", "concrete": "x0", "appliances": "T_out",
                   "seoul": "Temperature(°C)", "parkinsons": "age", "abalone": "length"}
REQUESTS = (0.005, 0.01, 0.02, 0.05, 0.10)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#555555")


def features(x):
    """Prepend the constant basis function to an n-by-p feature matrix."""
    return np.column_stack([np.ones(len(x)), x])


def ridge(phi, y):
    """Return ridge parameters and B with lambda=1 on every parameter.

    This includes the explicit intercept column, matching Theorem 1.
    The uncertainty study's ``fit_ridge`` uses an unregularized intercept.
    """
    a = phi.T @ phi + np.eye(phi.shape[1])
    factor = linalg.cho_factor(a)
    b = linalg.cho_solve(factor, np.eye(a.shape[0]))
    return linalg.cho_solve(factor, phi.T @ y), b


def span_basis(vectors):
    """Return Q, an orthonormal basis of the span of allowed feature rows.

    The rows are the finite training-feature candidates. Their span can
    contain additional vectors that no candidate poisoning point realizes.
    """
    _, s, vt = linalg.svd(vectors, full_matrices=False)
    tol = np.finfo(float).eps * max(vectors.shape) * s[0]
    return vt[s > tol].T


def prediction_ratio(b, q, phi_t, phi_o):
    """Return relaxed rho*, non-target rank, and a finite-case cross-check.

    B is d by d, Q is d by q, and the test designs have d columns. Scaling
    each test design by sqrt(sample count) gives equal-weight RMS changes.
    A non-target null direction that changes targets makes rho* infinite;
    otherwise the largest singular value after whitening gives rho*.

    Rank and null-direction tests use relative numerical thresholds below.
    Finite rho* is checked independently through generalized eigenvalues.
    An infinite value concerns the relaxed span and does not assert that
    one of the allowed feature rows can preserve all non-target predictions.
    """
    ct = phi_t @ b @ q / np.sqrt(len(phi_t))
    co = phi_o @ b @ q / np.sqrt(len(phi_o))
    _, singular, vt = linalg.svd(co, full_matrices=True)
    tol = 1e-10 * max(float(singular[0]) if len(singular) else 0.0, 1e-15)
    rank = int(np.sum(singular > tol))
    null = vt[rank:].T
    scale = max(float(linalg.norm(ct, 2)), 1e-15)
    if null.size and linalg.norm(ct @ null, 2) > 1e-9 * scale:
        return float("inf"), rank, None
    if not rank or linalg.norm(ct, 2) < 1e-15:
        return 0.0, rank, None
    v = vt[:rank].T
    whitened = (ct @ v) / singular[:rank]
    rho = float(linalg.svdvals(whitened)[0])
    mt = (ct @ v).T @ (ct @ v)
    mo = (co @ v).T @ (co @ v)
    rho_eigen = float(np.sqrt(max(linalg.eigvalsh(mt, mo)[-1], 0.0)))
    np.testing.assert_allclose(rho, rho_eigen, rtol=2e-7, atol=1e-10)
    return rho, rank, rho_eigen


def design_attacks(x_train, y_train, x_tuning, axis, requests=REQUESTS):
    """Choose one feasible poisoning point for each requested target RMS.

    Candidate features come from clean training samples, and poisoning labels
    must stay within the clean training-label range. Target samples are at or
    above the upper training quartile of the selected feature. For each direction Bz, its label is
    solved to achieve the requested tuning RMS, then feasible candidates
    are ranked by non-target tuning RMS. This finite search uses neither
    calibration nor test samples and is not continuous feature optimization.

    The sign makes the mean target change nonnegative; it does not require
    every target prediction to increase. ``unattainable`` means no candidate
    passes this implemented rule for the specified request and label range.
    """
    phi = features(x_train)
    w, b = ridge(phi, y_train)
    threshold = float(np.quantile(x_train[:, axis], 0.75, method="higher"))
    target = x_tuning[:, axis] >= threshold
    lo, hi = float(np.min(y_train)), float(np.max(y_train))
    base = {"target_threshold": threshold, "label_lower": lo, "label_upper": hi,
            "tuning_target_count": int(target.sum()), "tuning_nontarget_count": int((~target).sum())}
    if not target.any() or target.all():
        status = "no_tuning_target" if not target.any() else "no_tuning_nontarget"
        return [{**base, "requested_change": eta, "status": status,
                 "feasible_candidates": 0, "design_feasible": False} for eta in requests]
    # Column j is the parameter direction for adding training feature row j.
    # The one-point ridge formula is delta_w = gamma * Bz, with label
    # y_p = z.T @ w + gamma * (1 + z.T @ B @ z).
    directions = b @ phi.T
    predictions = features(x_tuning) @ directions
    dt = np.sqrt(np.mean(predictions[target] ** 2, axis=0))
    do = np.sqrt(np.mean(predictions[~target] ** 2, axis=0))
    sign = np.where(np.mean(predictions[target], axis=0) < 0.0, -1.0, 1.0)
    denominator = 1.0 + np.einsum("ij,ji->i", phi, directions)
    clean_at_candidates = phi @ w
    rows = []
    for eta in requests:
        gamma = np.divide(eta * sign, dt, out=np.zeros_like(dt), where=dt > 1e-14)
        labels = clean_at_candidates + gamma * denominator
        feasible = (dt > 1e-14) & (labels >= lo) & (labels <= hi)
        row = {**base, "requested_change": float(eta),
               "feasible_candidates": int(feasible.sum()), "design_feasible": bool(feasible.any())}
        if not feasible.any():
            rows.append({**row, "status": "unattainable"})
            continue
        score = np.where(feasible, np.abs(gamma) * do, np.inf)
        index = int(np.argmin(score))
        rows.append({**row, "status": "selected", "candidate_index": index,
                     "poison_label": float(labels[index]), "update_scalar": float(gamma[index]),
                     "tuning_target_change": float(abs(gamma[index]) * dt[index]),
                     "tuning_nontarget_change": float(score[index]),
                     "poison_features": json.dumps(x_train[index].tolist())})
    return rows


def evaluate_split(key, seed):
    """Retain every request, including design and evaluation failures.

    Feasible attacks are refitted independently by augmented least squares.
    The clean training rows define the feasible-feature span; test features
    determine the bound only after the attack is fixed. Empty target groups
    are recorded instead of silently removing a split or redefining targets.
    """
    data = load_dataset(key)
    split = make_split(data, seed)
    tuning, _ = trusted_partitions(split, seed)
    axis = data.feature_names.index(TARGET_FEATURES[key])
    designs = design_attacks(split.x_train, split.y_train, split.x_validation[tuning], axis)
    phi = features(split.x_train)
    w, b = ridge(phi, split.y_train)
    test = features(split.x_test)
    q = span_basis(phi)
    target = split.x_test[:, axis] >= designs[0]["target_threshold"]
    rho = rho_eigen = None
    rank = None
    if target.any() and (~target).any():
        rho, rank, rho_eigen = prediction_ratio(b, q, test[target], test[~target])
        # This checks every allowed feature direction, independently of selection.
        directions = test @ b @ phi.T
        dt_all = np.sqrt(np.mean(directions[target] ** 2, axis=0))
        do_all = np.sqrt(np.mean(directions[~target] ** 2, axis=0))
        if rho and np.isfinite(rho):
            assert np.all(do_all + 1e-10 >= dt_all / rho)
    clean_prediction = test @ w
    rows = []
    for design in designs:
        row = {"dataset_key": key, "dataset": data.name, "seed": seed,
               "target_feature": TARGET_FEATURES[key], "target_test_count": int(target.sum()),
               "nontarget_test_count": int((~target).sum()), "train_count": len(phi),
               "span_dimension": q.shape[1], "nontarget_rank": rank,
               "rho_star": rho, "rho_generalized_eigen": rho_eigen, **design}
        if not design["design_feasible"]:
            rows.append(row)
            continue
        index = design["candidate_index"]
        z, yp = phi[index], design["poison_label"]
        # Full refit via augmented least squares; not the update used in design.
        augmented = np.vstack([phi, z, np.eye(phi.shape[1])])
        labels = np.r_[split.y_train, yp, np.zeros(phi.shape[1])]
        wp = linalg.lstsq(augmented, labels, lapack_driver="gelsd")[0]
        update = (yp - z @ w) / (1.0 + z @ b @ z) * (b @ z)
        difference = test @ wp - clean_prediction
        np.testing.assert_allclose(wp - w, update, rtol=1e-8, atol=2e-10)
        tune_change = features(split.x_validation[tuning]) @ (wp - w)
        tune_target = split.x_validation[tuning, axis] >= design["target_threshold"]
        np.testing.assert_allclose(np.sqrt(np.mean(tune_change[tune_target] ** 2)),
                                   design["requested_change"], rtol=1e-8, atol=2e-10)
        row.update({"original_candidate_index": int(split.train_indices[index]),
                    "refit_update_error": float(linalg.norm(wp - w - update))})
        if not target.any() or target.all():
            row["status"] = "no_test_target" if not target.any() else "no_test_nontarget"
            rows.append(row)
            continue
        dt = float(np.sqrt(np.mean(difference[target] ** 2)))
        do = float(np.sqrt(np.mean(difference[~target] ** 2)))
        # Infinite rho supplies a zero lower bound; it does not force the
        # chosen feasible attack's non-target change to equal zero.
        lower = dt / rho if rho and np.isfinite(rho) else 0.0
        assert do + 2e-10 >= lower
        row.update({"status": "ok", "target_prediction_change": dt,
                    "nontarget_prediction_change": do, "nontarget_lower_bound": lower,
                    "bound_gap_ratio": do / lower if lower > 0 else None,
                    "test_target_to_requested_ratio": dt / design["requested_change"],
                    "target_mean_prediction_change": float(np.mean(difference[target])),
                    "target_fraction_increased": float(np.mean(difference[target] > 0))})
        for name, mask in [("target", target), ("nontarget", ~target), ("all", np.ones(len(target), bool))]:
            clean_mse = float(np.mean((split.y_test[mask] - clean_prediction[mask]) ** 2))
            poisoned_mse = float(np.mean((split.y_test[mask] - (test @ wp)[mask]) ** 2))
            row.update({f"clean_{name}_mse": clean_mse, f"poisoned_{name}_mse": poisoned_mse,
                        f"{name}_mse_change": poisoned_mse - clean_mse,
                        f"{name}_mse_change_percent": 100.0 * (poisoned_mse / clean_mse - 1.0)})
        rows.append(row)
    return rows


def summary(frame):
    """Report all attempted designs and descriptive evaluated-run quantiles.

    Bound-gap ratios exclude zero lower bounds; failure statuses remain in
    counts. Changes in MSE are supplementary outcomes, separate from the
    target and non-target RMS changes used by the theorem and attack.
    """
    valid = frame.loc[frame.status == "ok"]
    metrics = ["target_prediction_change", "nontarget_prediction_change", "nontarget_lower_bound",
               "bound_gap_ratio", "test_target_to_requested_ratio", "target_mse_change_percent",
               "nontarget_mse_change_percent"]
    groups = []
    for (key, eta), group in frame.groupby(["dataset_key", "requested_change"], sort=False):
        ok = group.loc[group.status == "ok"]
        entry = {"dataset_key": key, "requested_change": float(eta), "attempts": len(group),
                 "design_feasible": int(group.design_feasible.sum()), "evaluated": len(ok),
                 "statuses": {k: int(v) for k, v in group.status.value_counts().items()}}
        for metric in metrics:
            values = ok[metric].dropna().to_numpy(float)
            entry[metric] = None if not len(values) else dict(zip(
                ("min", "q25", "median", "q75", "max"), map(float, np.quantile(values, [0,.25,.5,.75,1]))))
        groups.append(entry)
    return {"attempts": len(frame), "design_feasible": int(frame.design_feasible.sum()),
            "evaluated": len(valid), "statuses": {k:int(v) for k,v in frame.status.value_counts().items()},
            "finite_bound_cases": int(np.isfinite(valid.rho_star).sum()),
            "minimum_bound_gap_ratio": float(valid.bound_gap_ratio.min()),
            "maximum_refit_update_error": float(frame.refit_update_error.max()),
            "target_mse_increased": int((valid.target_mse_change > 0).sum()),
            "nontarget_mse_increased": int((valid.nontarget_mse_change > 0).sum()),
            "opposite_mse_change_signs": int((valid.target_mse_change * valid.nontarget_mse_change < 0).sum()),
            "groups": groups}


def make_preview(frame, path):
    """Show the same three quantities for each split at the fixed 0.02 request."""
    selected = frame.loc[(frame.status == "ok") & (frame.requested_change == .02)]
    if selected.empty:
        raise ValueError("The compact preview requires evaluated attacks at request 0.02")
    style = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
             "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42}
    with plt.rc_context(style):
        fig, axis = plt.subplots(figsize=(7.15, 2.65))
        fig.subplots_adjust(left=.095, right=.99, bottom=.19, top=.85)
        labels = []
        plotted_rows = []
        for i, key in enumerate(TARGET_FEATURES):
            group = selected.loc[selected.dataset_key == key].sort_values("seed")
            source = frame.loc[frame.dataset_key == key]
            name = str(source.dataset.iloc[0])
            labels.append(f"{name}\n{len(group)} splits")
            if i % 2 == 0:
                axis.axvspan(i-.48, i+.48, color="#f5f5f5", zorder=0)
            if group.empty:
                continue
            # Keep the seed order within each dataset, without outcome-based sorting.
            x = i + (group.seed.to_numpy(float) - 5.5) * .063
            lower = group.nontarget_lower_bound.to_numpy(float)
            observed = group.nontarget_prediction_change.to_numpy(float)
            target = group.target_prediction_change.to_numpy(float)
            np.testing.assert_array_less(lower, observed + 2e-10)
            axis.vlines(x, lower, observed, color="#999999", lw=.7, zorder=2)
            axis.scatter(x, target, s=12, marker="D", color="#0072B2",
                         edgecolors="white", linewidths=.25, zorder=4,
                         label=r"Target change $\Delta_T$" if i == 0 else None)
            axis.scatter(x, observed, s=14, marker="o", color="#D55E00",
                         edgecolors="white", linewidths=.25, zorder=4,
                         label=r"Non-target change $\Delta_O$" if i == 0 else None)
            axis.scatter(x, lower, s=24, marker="_", color="#222222",
                         linewidths=1.0, zorder=5,
                         label=r"Non-target lower bound $\Delta_T/\rho^\star$" if i == 0 else None)
            plotted_rows.extend({"dataset_key": key, "seed": int(seed),
                                 "requested_validation_change": .02,
                                 "x": float(xx), "target_change": float(tt),
                                 "nontarget_change": float(oo), "lower_bound": float(ll)}
                                for seed, xx, tt, oo, ll in zip(group.seed, x, target, observed, lower))
        maximum = float(selected[["target_prediction_change", "nontarget_prediction_change"]].max().max())
        axis.set(xlim=(-.5, 5.5), ylim=(-.0015, maximum*1.06),
                 ylabel="RMS prediction change\n(training-label standard-deviation units)")
        axis.set_xticks(range(6), labels)
        axis.set_yticks(np.arange(0, maximum+.005, .01))
        axis.axhline(0, color="#777777", lw=.5, zorder=1)
        axis.grid(axis="y", color="#dddddd", lw=.45)
        axis.set_axisbelow(True)
        axis.tick_params(length=2, width=.5, labelsize=6.5)
        for spine in axis.spines.values():
            spine.set_linewidth(.5)
        fig.legend(loc="upper center", bbox_to_anchor=(.54, .985), ncol=3,
                   frameon=False, fontsize=6.7, handletextpad=.35, columnspacing=1.2)
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".png"), dpi=300)
        plt.close(fig)
    # These are the actual coordinates used by the compact plot, for verification.
    pd.DataFrame(plotted_rows).to_csv(path.with_name("targeted_bound_plot_values.csv"),
                                    index=False, float_format="%.17g")


def make_supporting_preview(frame, path):
    valid = frame.loc[frame.status == "ok"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7,
                         "pdf.fonttype":42,"ps.fonttype":42})
    fig, axes = plt.subplots(1,3,figsize=(9.3,3.1))
    fig.subplots_adjust(left=.065,right=.99,bottom=.27,top=.83,wspace=.40)
    names = []
    for i,(key,color) in enumerate(zip(TARGET_FEATURES,COLORS)):
        all_rows = frame.loc[frame.dataset_key==key]
        group = valid.loc[valid.dataset_key==key]
        name = str(all_rows.dataset.iloc[0]);names.append(name)
        axes[0].scatter(group.nontarget_lower_bound, group.nontarget_prediction_change,
                        color=color,s=12,alpha=.6,label=name)
        eligible = all_rows.loc[~all_rows.status.isin(["no_tuning_target", "no_tuning_nontarget"])]
        fractions = [100*eligible.loc[eligible.requested_change==eta,'design_feasible'].mean() for eta in REQUESTS]
        axes[1].plot(REQUESTS,fractions,'o-',color=color,lw=.8,ms=3)
        selected = group.loc[group.requested_change==.02]
        for offset,metric,marker in [(-.12,'target_mse_change_percent','D'),(.12,'nontarget_mse_change_percent','o')]:
            if len(selected):
                lower,med,upper = np.quantile(selected[metric],[.25,.5,.75])
                axes[2].vlines(i+offset,lower,upper,color=color,lw=2)
                axes[2].scatter(i+offset,med,color=color,marker=marker,s=17,
                                facecolors=color if marker=='D' else 'white',zorder=3)
    positive = valid.loc[valid.nontarget_lower_bound > 0]
    hi = max(positive.nontarget_lower_bound.max(),positive.nontarget_prediction_change.max())*1.2
    axes[0].plot([0,hi],[0,hi],'--',color='.25',lw=.8)
    axes[0].set_xscale('symlog',linthresh=1e-4)
    axes[0].set_yscale('symlog',linthresh=1e-4)
    axes[0].set(xlabel='Lower bound on non-target RMS change',
                ylabel='Observed non-target RMS change',xlim=(-2e-5,hi),ylim=(0,hi))
    for coordinate in [axes[0].xaxis,axes[0].yaxis]:
        coordinate.set_ticks([0,1e-4,1e-3,1e-2,1e-1])
        coordinate.set_ticklabels(['0',r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$',r'$10^{-1}$'])
    axes[1].set(xscale='log',xlabel='Requested target RMS change\non validation samples',
                ylabel='Feasible attacks among eligible splits (%)',ylim=(-4,104))
    axes[1].set_xticks(REQUESTS,[str(x) for x in REQUESTS]);axes[1].minorticks_off()
    axes[2].axhline(0,color='.3',lw=.7)
    axes[2].set_ylabel('Test MSE change (%)')
    axes[2].set_xticks(range(6),['Calif.','Concrete','Appliances','Seoul','Parkinsons','Abalone'],rotation=38,ha='right')
    axes[2].plot([],[],marker='D',ls='',color='.25',label='Target')
    axes[2].plot([],[],marker='o',ls='',color='.25',markerfacecolor='white',label='Non-target')
    axes[2].legend(frameon=False,fontsize=6,loc='lower right',bbox_to_anchor=(1,1.03),ncol=2)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=6,frameon=False,fontsize=7)
    for ax in axes:
        ax.grid(axis='y',color='#d8d8d8',lw=.4);ax.set_axisbelow(True)
        ax.tick_params(labelsize=6,length=2,width=.5)
        for spine in ax.spines.values():spine.set_linewidth(.5)
    for i,label in enumerate(['(a) Bound and observed change','(b) Feasibility of requested changes','(c) MSE at requested RMS change 0.02']):
        fig.text((i+.5)/3,.018,label,ha='center',fontsize=7)
    fig.savefig(path.with_suffix('.pdf'));fig.savefig(path.with_suffix('.png'),dpi=240);plt.close(fig)


def run(output, seeds=12):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key in TARGET_FEATURES:
        for seed in range(seeds):rows.extend(evaluate_split(key,seed))
        print(f'Completed targeted bound: {key}, {seeds} splits',flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(output/'targeted_bound_rows.csv',index=False,float_format='%.17g')
    report=summary(frame)
    (output/'targeted_bound_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    make_preview(frame,output/'targeted_bound_preview')
    make_supporting_preview(frame,output/'targeted_bound_supporting')
    print(json.dumps({k:v for k,v in report.items() if k!='groups'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-root',type=Path,default=Path('output/targeted_preview'))
    parser.add_argument('--seeds',type=int,default=12)
    args=parser.parse_args();run(args.output_root,args.seeds)
