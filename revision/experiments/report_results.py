"""Recompute the reported comparisons and supporting tables from per-run CSV files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'experiments/results'
NAMES={'california':'California','concrete':'Concrete','appliances':'Appliances',
       'seoul':'Seoul','parkinsons':'Parkinsons','abalone':'Abalone'}


def table(caption,label,columns,header,rows):
    return '\n'.join([r'\begin{table}[t]',r'\caption{\rev{'+caption+'}}',
        r'\label{'+label+'}',r'\centering\small\begin{revision}',
        r'\begin{tabular}{@{}'+columns+r'@{}}',r'\toprule',*header,r'\midrule',
        *rows,r'\bottomrule\end{tabular}\end{revision}',r'\end{table}'])


def main():
    frame=pd.read_csv(RESULTS/'injection_budgets.csv')
    assert len(frame)==720
    valid=frame[frame.status=='ok']
    assert len(valid)==604
    np.testing.assert_array_less(valid.nontarget_lower_bound.to_numpy()-2e-9,
                                 valid.nontarget_prediction_change.to_numpy())
    assert valid.normal_equation_error.max()<2e-8
    one=frame[frame.max_points==1]
    five=frame[frame.max_points==5]
    paired=one.merge(five,on=['dataset_key','seed','requested_change'],suffixes=('_one','_five'))
    paired=paired[(paired.status_one=='ok')&(paired.status_five=='ok')].copy()
    paired['reduction']=100*(1-(paired.nontarget_prediction_change_five/paired.target_prediction_change_five)
                           /(paired.nontarget_prediction_change_one/paired.target_prediction_change_one))
    assert len(paired)==267
    assert (paired.reduction>1e-5).sum()==215
    rows=[]
    for key,name in NAMES.items():
        group=paired[paired.dataset_key==key]
        v=group.reduction.quantile([.25,.5,.75])
        counts=[int(sum((frame.dataset_key==key)&(frame.max_points==b)&(frame.status=='ok'))) for b in (1,5)]
        rows.append(f'{name} & {counts[0]} & {counts[1]} & {v.loc[.5]:.1f} [{v.loc[.25]:.1f}, {v.loc[.75]:.1f}] '+r'\\')
    tables=[table(r'One-point and five-point attacks across all five requested changes. Counts are evaluated requests. Reductions in $\Delta_O/\Delta_T$ use requests evaluable under both budgets; brackets give the interquartile range.',
                  'tab:revision-targeted','lrrl',[r'Dataset & One & Five & Reduction (\%) \\'],rows)]
    controls=pd.read_csv(RESULTS/'interval_controls.csv')
    assert len(controls)==576
    trusted=controls[controls.scale_source=='trusted_tuning']
    assert (trusted.target_abstention_change_pp==0).all()
    assert trusted.maximum_halfwidth_change.max()<1e-8
    assert controls.parameter_error.max()<2e-10
    filtered=controls[(controls.limit=='validation_q99')&(controls.direction=='target_envelope')]
    comparison=filtered[filtered.scale_source=='training'].merge(
        filtered[filtered.scale_source=='trusted_tuning'],on=['dataset_key','seed'],suffixes=('_tr','_trusted'))
    rows=[]
    for key,name in NAMES.items():
        g=comparison[comparison.dataset_key==key]
        rows.append(f'{name} & {100*g.clean_target_coverage_tr.median():.1f} & {100*g.clean_target_coverage_trusted.median():.1f} & {(g.clean_target_width_trusted/g.clean_target_width_tr).median():.2f} '+r'\\')
    tables.append(table(r'Clean intervals for the trusted-data control. Coverage is the dataset median target coverage (\%); width is the median paired ratio of trusted-scale to training-scale target widths. Both estimators use the same trusted-data budget.',
                        'tab:revision-control','lrrr',
                        [r' & \multicolumn{2}{c}{Coverage (\%)} & Width ratio \\',r'Dataset & Training & Trusted & Trusted/training \\'],rows))
    unknown=pd.read_csv(RESULTS/'unknown_noise.csv')
    assert len(unknown)==600
    assert unknown.mean_prediction_change.max()<2e-10
    rows=[]
    for magnitude,g in unknown.groupby('residual_magnitude'):
        row=[str(magnitude)]
        for metric in ['target_prediction_width_change_percent','nontarget_prediction_width_change_percent']:
            q=g[metric].quantile([.25,.5,.75])
            row.append(f'{q.loc[.5]:.2f} [{q.loc[.25]:.2f}, {q.loc[.75]:.2f}]')
        rows.append(' & '.join(row)+r' \\')
    tables.append(table(r'Unknown-noise injection: median change in 95\% prediction-interval width over 200 paired runs, with interquartile ranges. All settings preserve posterior-mean predictions.',
                        'tab:revision-unknown','lll',[r'Residual magnitude & Target (\%) & Non-target (\%) \\'],rows))
    (ROOT/'revision_results_tables.tex').write_text('\n'.join(tables)+'\n')
    ratio=one[(one.status=='ok')&(one.nontarget_lower_bound>0)].copy()
    ratio['ratio']=ratio.nontarget_prediction_change/(ratio.target_prediction_change/ratio.rho_star)
    medians=ratio.groupby('dataset_key').ratio.median()
    checks={'targeted_requests':len(frame),'targeted_evaluations':len(valid),
            'paired_requests':len(paired),'paired_test_improvements':int(sum(paired.reduction>1e-5)),
            'paired_test_reduction_quantiles':dict(zip(['q25','median','q75'],map(float,paired.reduction.quantile([.25,.5,.75])))),
            'original_ratio_dataset_medians':medians.to_dict(),
            'interval_control_rows':len(controls),'trusted_control_rows':len(trusted),
            'trusted_control_decision_changes':0,'unknown_noise_runs':len(unknown)}
    (RESULTS/'reported_values_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
