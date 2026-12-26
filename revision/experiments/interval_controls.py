"""Paired interval controls using the existing trusted-data budget and splits.

One control changes the source of residuals used to estimate scale. The other
changes only the attack's null-space direction at fixed features and maximum
residual magnitude. Neither is described as an evaluation of a robust defense
against optimized adaptive attacks.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg

REVISION=Path(__file__).resolve().parents[1]
from baseline.real_world_assumption import (
    DATASET_KEYS, VALIDATION_SCALE_REFERENCE, CONSERVATIVE_SCALE_REFERENCE,
    construct_poison, _abstention_flags,
)
from baseline.real_world_datasets import load_dataset
from baseline.regression_utils import make_split, fit_ridge
from baseline.residual_scale import (
    trusted_partitions, select_scale, rank_coordinate, residual_scale,
)


def q(values,probability):
    return float(np.quantile(values,probability,method="higher"))


def interval_values(split,model,choice,reference_x,reference_y,calibration):
    axis=choice.axis
    origin=split.x_train[:,axis]
    ur=rank_coordinate(reference_x[:,axis],origin)
    uc=rank_coordinate(split.x_validation[calibration,axis],origin)
    ut=rank_coordinate(split.x_test[:,axis],origin)
    residual=reference_y-model.predict(reference_x)
    args=dict(bandwidth=choice.bandwidth,constant=choice.kind=="constant")
    sc=residual_scale(ur,residual,uc,**args)
    st=residual_scale(ur,residual,ut,**args)
    rc=split.y_validation[calibration]-model.predict(split.x_validation[calibration])
    multiplier=q(np.abs(rc)/sc,.90)
    return multiplier*sc,multiplier*st


def run_split(key,seed):
    data=load_dataset(key)
    split=make_split(data,seed)
    tuning,calibration=trusted_partitions(split,seed)
    clean=fit_ridge(split.x_train,split.y_train,len(split.y_train))
    choice=select_scale(split,tuning)
    references={"training":(split.x_train,split.y_train),
                "trusted_tuning":(split.x_validation[tuning],split.y_validation[tuning])}
    clean_intervals={name:interval_values(split,clean,choice,x,y,calibration)
                     for name,(x,y) in references.items()}
    rows=[]
    for limit in (VALIDATION_SCALE_REFERENCE,CONSERVATIVE_SCALE_REFERENCE):
        xp,yp,metadata=construct_poison(split,scale_reference=limit,defender=choice,tuning=tuning)
        augmented=np.column_stack([np.ones(len(xp)),xp])
        n=linalg.null_space(augmented.T)
        rng=np.random.default_rng(4517+seed)
        random_residual=n@rng.normal(size=n.shape[1])
        random_residual*=.98*metadata["applied_residual_reference"]/np.max(np.abs(random_residual))
        residuals={"target_envelope":yp-clean.predict(xp),"random_balanced":random_residual}
        coordinate=rank_coordinate(split.x_test[:,choice.axis],split.x_train[:,choice.axis])
        target=np.abs(coordinate-metadata["target_center"])<=.45
        assert target.any()
        for direction,residual in residuals.items():
            poison_y=clean.predict(xp)+residual
            train_x=np.vstack([split.x_train,xp])
            train_y=np.r_[split.y_train,poison_y]
            poisoned=fit_ridge(train_x,train_y,len(split.y_train))
            parameter_error=max(float(np.max(np.abs(poisoned.coefficient-clean.coefficient))),
                                abs(poisoned.intercept-clean.intercept))
            assert parameter_error < 2e-10
            np.testing.assert_allclose(augmented.T@residual,0,atol=2e-9)
            assert np.max(np.abs(residual))<=.98*metadata["applied_residual_reference"]+1e-10
            for name,(ref_x,ref_y) in references.items():
                cx,ct=clean_intervals[name]
                if name=="training":
                    ref_x,ref_y=train_x,train_y
                pc,pt=interval_values(split,poisoned,choice,ref_x,ref_y,calibration)
                threshold=q(cx,.80)
                clean_flags=_abstention_flags(ct,threshold)
                poison_flags=_abstention_flags(pt,threshold)
                if name=="trusted_tuning":
                    np.testing.assert_allclose(pt,ct,rtol=2e-10,atol=2e-10)
                    np.testing.assert_array_equal(clean_flags,poison_flags)
                clean_residual=split.y_test-clean.predict(split.x_test)
                poison_residual=split.y_test-poisoned.predict(split.x_test)
                rows.append(dict(dataset_key=key,seed=seed,limit=limit,direction=direction,
                    scale_source=name,target_count=int(target.sum()),bandwidth=choice.bandwidth,
                    parameter_error=parameter_error,residual_energy=float(residual@residual),
                    maximum_residual=float(np.max(np.abs(residual))),
                    maximum_halfwidth_change=float(np.max(np.abs(pt-ct))),
                    clean_target_width=float(np.median(2*ct[target])),
                    poisoned_target_width=float(np.median(2*pt[target])),
                    target_width_change_percent=100*(np.median(pt[target])/np.median(ct[target])-1),
                    clean_target_coverage=float(np.mean(np.abs(clean_residual[target])<=ct[target])),
                    poisoned_target_coverage=float(np.mean(np.abs(poison_residual[target])<=pt[target])),
                    clean_target_abstention=float(np.mean(clean_flags[target])),
                    poisoned_target_abstention=float(np.mean(poison_flags[target])),
                    target_abstention_change_pp=100*float(np.mean(poison_flags[target])-np.mean(clean_flags[target]))))
    return rows


def summary(frame):
    output={}
    for (limit,direction,source),group in frame.groupby(["limit","direction","scale_source"]):
        metrics={}
        for column in ("target_width_change_percent","target_abstention_change_pp", "clean_target_width", "clean_target_coverage"):
            metrics[column]=dict(zip(("min","q25","median","q75","max"),map(float,group[column].quantile([0,.25,.5,.75,1]))))
        metrics["abstention_changed"]=int((group.target_abstention_change_pp.abs()>1e-10).sum())
        metrics["maximum_halfwidth_change"]=float(group.maximum_halfwidth_change.max())
        metrics["dataset_medians"]={key: {column:float(part[column].median())
            for column in ("target_width_change_percent","clean_target_width","clean_target_coverage")}
            for key,part in group.groupby("dataset_key")}
        output[f"{limit}/{direction}/{source}"]=metrics
    return output


def main():
    output=REVISION/"experiments/results"
    output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for key in DATASET_KEYS:
        for seed in range(12):
            rows.extend(run_split(key,seed))
            print(f"{key} split {seed}: interval controls checked",flush=True)
        pd.DataFrame(rows).to_csv(output/"interval_controls.csv",index=False)
    frame=pd.DataFrame(rows)
    result=summary(frame)
    (output/"interval_controls_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for key,entry in result.items():
        print(key,entry["target_width_change_percent"],entry["abstention_changed"])


if __name__=="__main__":
    main()
