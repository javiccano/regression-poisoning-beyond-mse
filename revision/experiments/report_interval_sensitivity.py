"""Read interval attack results and write JSON summaries and LaTeX tables.

Every request remains in the counts, and zero-residual controls are
summarized separately. A separate script verifies the fitted models.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
RATES = (0.01, 0.025, 0.05, 0.10)
REGIONS = ("lower", "central", "upper")
LIMITS = ("validation_q99", "min_training_validation_q99")
NAMES = {"california": "California", "concrete": "Concrete",
         "appliances": "Appliances", "seoul": "Seoul",
         "parkinsons": "Parkinsons", "abalone": "Abalone"}
QUANTILES = ("min", "q25", "median", "q75", "max")
EFFECTS = tuple(f"{population}_{metric}" for population in ("target", "nontarget")
                for metric in ("width_change_percent", "coverage_change_pp",
                               "abstention_change_pp"))
METRICS = EFFECTS + tuple(f"{population}_{metric}" for population in ("target", "nontarget")
                         for metric in ("clean_width", "poisoned_width", "clean_coverage",
                                        "poisoned_coverage", "clean_abstention",
                                        "poisoned_abstention", "changed_decisions")) + (
    "residual_energy", "maximum_residual", "clean_test_mse", "poisoned_test_mse",
    "test_mse_change", "parameter_error", "prediction_change_rmse", "prediction_change_max",
    "residual_balance", "clean_interval_multiplier", "poisoned_interval_multiplier", "abstention_threshold")
COUNT_METRICS = ("budget_count", "realized_rate", "target_count", "nontarget_count",
                 "null_space_dimension", "selected_design_rank", "clean_count")
BUDGET_METRICS = tuple(metric for metric in COUNT_METRICS if metric not in ("target_count", "nontarget_count"))
KEYS = ["dataset_key", "seed", "nominal_rate", "region", "residual_limit"]


def native(value):
    return value.item() if isinstance(value, np.generic) else value


def distribution(values):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return None
    assert np.isfinite(values).all()
    return {"count": len(values), **dict(zip(QUANTILES, map(float, values.quantile([0, .25, .5, .75, 1]))))}


def tolerance(metric):
    return 1e-6 if metric.endswith("width_change_percent") else 1e-8


def signed_counts(values, tol):
    values = pd.Series(values, dtype=float).dropna()
    positive = int((values > tol).sum())
    negative = int((values < -tol).sum())
    return {"positive": positive, "negative": negative,
            "unchanged_within_tolerance": len(values) - positive - negative}


def summarize(group):
    good = group[group.status == "evaluated"]
    answer = {"requests": len(group), "evaluated": len(good),
              "statuses": {str(k): int(v) for k, v in group.status.value_counts().items()},
              "datasets": sorted(group.dataset_key.unique()),
              "metrics": {metric: distribution(good[metric]) for metric in METRICS},
              "request_geometry": {metric: distribution(group[metric]) for metric in COUNT_METRICS},
              "signed_counts": {metric: signed_counts(good[metric], tolerance(metric))
                                for metric in EFFECTS}}
    for population in ("target", "nontarget"):
        answer[f"evaluations_with_{population}_samples"] = int((good[f"{population}_count"] > 0).sum())
        answer[f"evaluations_with_changed_{population}_decisions"] = int(
            (good[f"{population}_changed_decisions"] > 0).sum())
        answer[f"evaluations_with_changed_{population}_abstention_rate"] = int(
            (good[f"{population}_abstention_change_pp"].abs() > 1e-8).sum())
    return answer


def grouped(frame, keys):
    answer = []
    for values, group in frame.groupby(keys, sort=True, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        answer.append(dict(zip(keys, map(native, values))) | summarize(group))
    return answer


def paired_rate_comparisons(frame, by_dataset=False):
    """Use exactly the same split and target region at each compared rate."""
    keys = (["dataset_key"] if by_dataset else []) + ["attack", "region", "residual_limit"]
    answer = []
    for values, group in frame.groupby(keys, sort=True):
        identity = dict(zip(keys, map(native, values)))
        for low, high in combinations(RATES, 2):
            left = group[group.nominal_rate == low]
            right = group[group.nominal_rate == high]
            both = left.merge(right, on=["dataset_key", "seed"], suffixes=("_low", "_high"),
                              validate="one_to_one")
            paired = both[(both.status_low == "evaluated") & (both.status_high == "evaluated")]
            metrics = {}
            for metric in EFFECTS + ("residual_energy", "maximum_residual"):
                difference = paired[f"{metric}_high"] - paired[f"{metric}_low"]
                metrics[metric] = {
                    "low_rate": distribution(paired[f"{metric}_low"]),
                    "high_rate": distribution(paired[f"{metric}_high"]),
                    "paired_high_minus_low": distribution(difference),
                    "paired_difference_signs": signed_counts(difference, tolerance(metric)),
                }
            answer.append(identity | {"low_rate": low, "high_rate": high,
                "common_requests": len(both), "common_evaluated": len(paired),
                "common_datasets": sorted(paired.dataset_key.unique()), "metrics": metrics})
    return answer


def matched_rate_series(frame):
    """Report all rates on one fixed feasible subset, including empty subsets."""
    answer = []
    rate_sets = (RATES, RATES[1:], RATES[2:])
    for values, group in frame.groupby(["attack", "region", "residual_limit"], sort=True):
        for rates in rate_sets:
            available = group[(group.status == "evaluated") & group.nominal_rate.isin(rates)]
            counts = available.groupby(["dataset_key", "seed"]).nominal_rate.nunique()
            common = counts[counts == len(rates)].reset_index()[["dataset_key", "seed"]]
            selected = available.merge(common, on=["dataset_key", "seed"], validate="many_to_one")
            answer.append(dict(zip(("attack", "region", "residual_limit"), values)) | {
                "rates": list(rates), "common_evaluated_splits": len(common),
                "common_datasets": sorted(common.dataset_key.unique()),
                "by_rate": [dict(nominal_rate=rate, **summarize(selected[selected.nominal_rate == rate]))
                            for rate in rates]})
    return answer


def paired_zero_controls(frame):
    """Each nonzero request is paired to its single corresponding zero control."""
    join = ["dataset_key", "seed", "nominal_rate", "region"]
    nonzero = frame[(frame.attack == "nonzero_balanced") & (frame.status == "evaluated")]
    zero = frame[(frame.attack == "zero_residual") & (frame.status == "evaluated")]
    paired = nonzero.merge(zero, on=join, suffixes=("_nonzero", "_zero"), validate="many_to_one")
    answer = []
    for values, group in paired.groupby(["nominal_rate", "region", "residual_limit_nonzero"], sort=True):
        metrics = {}
        for metric in EFFECTS:
            difference = group[f"{metric}_nonzero"] - group[f"{metric}_zero"]
            metrics[metric] = {
                "nonzero": distribution(group[f"{metric}_nonzero"]),
                "zero_control": distribution(group[f"{metric}_zero"]),
                "paired_nonzero_minus_zero": distribution(difference),
                "paired_difference_signs": signed_counts(difference, tolerance(metric)),
            }
        answer.append(dict(zip(("nominal_rate", "region", "residual_limit"), map(native, values))) | {
            "common_evaluated": len(group), "common_datasets": sorted(group.dataset_key.unique()),
            "metrics": metrics})
    return answer


def signed_number(value, decimals=1):
    if abs(value) < .5 * 10**(-decimals):
        return f"{0:.{decimals}f}"
    return f"{value:+.{decimals}f}"


def interval(values):
    q = distribution(values)
    if q is None:
        return "---"
    return (f"{signed_number(q['median'])} "
            f"[{signed_number(q['q25'])}, {signed_number(q['q75'])}]")


def table(caption, label, columns, header, rows, wide=False):
    kind = "table*" if wide else "table"
    return "\n".join([r"\begin{" + kind + "}[t]", r"\caption{\rev{" + caption + "}}",
        r"\label{" + label + "}", r"\centering\small\begin{revision}",
        r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule", *header, r"\midrule",
        *rows, r"\bottomrule\end{tabular}\end{revision}", r"\end{" + kind + "}"])


def make_tables(frame):
    rows = []
    for rate in RATES:
        for qi, region in enumerate(REGIONS):
            parts = []
            counts = []
            for limit in LIMITS:
                g = frame[(frame.attack == "nonzero_balanced") & (frame.nominal_rate == rate)
                          & (frame.region == region) & (frame.residual_limit == limit)
                          & (frame.status == "evaluated")]
                counts.append(len(g))
                changed = int((g.target_changed_decisions > 0).sum())
                parts += [interval(g.target_width_change_percent), str(changed) if len(g) else "---"]
            assert counts[0] == counts[1], "Use separate evaluated counts if residual-limit feasibility differs"
            rows.append(" & ".join([f"{100*rate:g}", f"{(.25,.5,.75)[qi]:.2f}", str(counts[0]), *parts]) + r" \\")
    caption = (r"Sensitivity of the balanced-residual attack. Each rate--quantile setting requests all 72 splits; "
               r"$n$ is the number supporting a nonzero balanced residual for the selected poisoning features, "
               r"identical under both limits. Centers use the displayed training-coordinate quantiles; target half-width is $0.45$. "
               r"Target masks coincide for some quantiles in six splits. "
               r"Width entries are signed percentage changes in median target interval width, summarized by median "
               r"[interquartile range]. Decision counts give the number of evaluations with at least one changed target abstention decision. "
               r"The two maximum-residual limits are $0.98q_{\rm val}$ and $0.98\min\{q_{\rm val},q_{\rm tr}\}$. "
               r"At 2.5\%, only California, Concrete and Abalone contribute; at 5\% and 10\%, all six datasets contribute. "
               r"The selected 1\% designs have no nonzero residual null space. Repeated splits and overlapping targets "
               r"are not independent replicates.")
    output = [table(caption, "tab:interval-sensitivity", "rrrlrlr", [
        r" & & & \multicolumn{2}{c}{Validation residuals} & \multicolumn{2}{c}{Training + validation residuals} \\",
        r"Nominal rate (\%) & Quantile & $n$ & Width change (\%) & Decisions & Width change (\%) & Decisions \\"], rows, True)]
    rows = []
    for rate in RATES:
        for qi, region in enumerate(REGIONS):
            g = frame[(frame.attack == "zero_residual") & (frame.nominal_rate == rate) & (frame.region == region)
                      & (frame.status == "evaluated")]
            q = distribution(g.target_width_change_percent)
            rows.append(" & ".join([f"{100*rate:g}", f"{(.25,.5,.75)[qi]:.2f}",
                interval(g.target_width_change_percent),
                f"[{signed_number(q['min'])}, {signed_number(q['max'])}]",
                str(int((g.target_changed_decisions > 0).sum()))]) + r" \\")
    output.append(table(
        r"Separate zero-residual controls using the same copied features and labels equal to clean predictions. "
        r"Each row contains 72 evaluations; 288 distinct injections are each evaluated on three target regions. "
        r"Width entries give median [interquartile range] and the full observed range of signed target width changes. "
        r"Decision counts give the number of evaluations with at least one changed target abstention decision. "
        r"Zero controls have no residual-limit setting.", "tab:interval-zero-control", "rrllr", [
            r"Nominal rate (\%) & Quantile & Width change (\%) & Range (\%) & Decisions \\"], rows, True))
    return "\n\n".join(output) + "\n"


def main():
    source = RESULTS / "interval_sensitivity.csv"
    frame = pd.read_csv(source)
    assert len(frame) == 2592
    assert not frame.duplicated(["attack"] + KEYS).any()
    assert set(frame.dataset_key) == set(NAMES)
    assert set(frame.nominal_rate) == set(RATES)
    assert set(frame.region) == set(REGIONS)
    assert (frame.target_half_width == .45).all()
    frame["test_mse_change"] = frame.poisoned_test_mse - frame.clean_test_mse
    nonzero = frame[frame.attack == "nonzero_balanced"]
    zero = frame[frame.attack == "zero_residual"]
    assert len(nonzero) == 1728 and len(zero) == 864
    assert nonzero.status.value_counts().to_dict() == {
        "evaluated": 1080, "no_nonzero_balanced_residual": 648}
    assert zero.status.eq("evaluated").all()
    assert set(nonzero.residual_limit) == set(LIMITS)
    assert set(zero.residual_limit) == {"not_applicable"}
    assert len(zero.drop_duplicates(["dataset_key", "seed", "nominal_rate"])) == 288
    assert nonzero.groupby(["nominal_rate", "region", "residual_limit"]).size().eq(72).all()
    assert zero.groupby(["nominal_rate", "region"]).size().eq(72).all()
    assert (zero.residual_energy == 0).all()
    geometry = frame.drop_duplicates(["dataset_key", "seed", "nominal_rate"])
    targets = frame[["dataset_key", "seed", "region", "center", "target_count", "nontarget_count",
                     "coincident_target_regions"]].drop_duplicates()
    coincident = targets[targets.coincident_target_regions.notna()]
    zero_injections = zero.assign(all_changed_decisions=zero.target_changed_decisions.fillna(0)
                                  + zero.nontarget_changed_decisions.fillna(0))
    assert zero_injections.groupby(["dataset_key", "seed", "nominal_rate"]).all_changed_decisions.nunique().eq(1).all()
    zero_injections = zero_injections.drop_duplicates(["dataset_key", "seed", "nominal_rate"])
    result = {
        "source": str(source.relative_to(ROOT)),
        "scope": "Descriptive summaries of retained requests; independent per-row verification is separate.",
        "comparison_notes": [
            "Failed requests remain in denominators; metric distributions use status=evaluated only.",
            "Repeated splits, two residual limits, and overlapping target regions are not independent replicates.",
            "A no_nonzero_balanced_residual status concerns the selected feature vectors, not every attack at that budget.",
            "Zero controls are 288 injections evaluated on three regions, with no residual-limit duplication.",
            "Effects are signed; numerical sign counts use 1e-6 percent for widths and 1e-8 percentage points for rates.",
            "Distribution counts state the number of available values; absent non-target samples have no non-target metric.",
            "Paired rate differences are high minus low on common evaluated splits; no feasible common subset is hidden.",
            "Rate changes alter selected features, residual direction, and total residual energy; they are not fixed-energy comparisons.",
            "Center changes alter both attack residual allocation and the evaluated target sample; regions can overlap or coincide.",
            "Paired nonzero-minus-zero differences use the matching zero control once per comparison and do not pool control rows across limits.",
        ],
        "overall_separate": grouped(frame, ["attack"]),
        "by_setting": grouped(frame, ["attack", "nominal_rate", "region", "residual_limit"]),
        "by_dataset_setting": grouped(frame, ["dataset_key", "attack", "nominal_rate", "region", "residual_limit"]),
        "by_dataset_separate": grouped(frame, ["dataset_key", "attack"]),
        "by_rate_separate": grouped(frame, ["attack", "nominal_rate", "residual_limit"]),
        "paired_rates": paired_rate_comparisons(frame),
        "paired_rates_by_dataset": paired_rate_comparisons(frame, True),
        "matched_rate_series": matched_rate_series(frame),
        "paired_nonzero_and_zero": paired_zero_controls(frame),
        "budget_geometry": [{"dataset_key": key, "nominal_rate": float(rate),
                             **{metric: distribution(group[metric]) for metric in BUDGET_METRICS}}
                            for (key, rate), group in geometry.groupby(["dataset_key", "nominal_rate"])],
        "target_sample_counts": [{"dataset_key": key, "region": region,
                                  "target_count": distribution(group.target_count),
                                  "nontarget_count": distribution(group.nontarget_count),
                                  "center": distribution(group.center)}
                                 for (key, region), group in targets.groupby(["dataset_key", "region"])],
        "coincident_target_masks": json.loads(coincident.to_json(orient="records")),
        "zero_distinct_injections": {"count": len(zero_injections),
            "with_any_changed_test_decision": int((zero_injections.all_changed_decisions > 0).sum()),
            "by_rate": [{"nominal_rate": float(rate), "count": len(group),
                         "with_any_changed_test_decision": int((group.all_changed_decisions > 0).sum()),
                         "all_changed_decisions": distribution(group.all_changed_decisions)}
                        for rate, group in zero_injections.groupby("nominal_rate")]},
    }
    (RESULTS / "interval_sensitivity_interpretation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (ROOT / "interval_sensitivity_tables.tex").write_text(make_tables(frame))
    print(json.dumps({"requests": len(frame),
        "nonzero_statuses": nonzero.status.value_counts().to_dict(),
        "zero_statuses": zero.status.value_counts().to_dict(),
        "tables": str(ROOT / "interval_sensitivity_tables.tex")}, indent=2))


if __name__ == "__main__":
    main()
