# Additional experiments for the revised paper

This folder reproduces the comparisons added during the review discussion.
It includes the original splitting and fitting routines and the experiment
scripts. The deposited per-run results are in
[reference_results/revision](../../reference_results/revision/experiments/results).

Run `python reproduce.py` from the deposit root to copy the six datasets into
the run directory and execute the experiments. To run individual stages, use
the same Python environment from the generated copy of this folder.

```bash
python compare_injection_budgets.py
python interval_controls.py
python unknown_noise.py
python interval_sensitivity.py
python verify_interval_sensitivity.py
python report_results.py
python report_interval_sensitivity.py
```

The scripts write CSV files and JSON summaries to `results/`. The report script
checks the summaries and writes the supporting LaTeX tables. On systems with
many BLAS threads, setting `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`
avoids unnecessary thread overhead for these small linear algebra problems.

- `compare_injection_budgets.py` evaluates one-point and five-point budgets on
  six datasets, 12 splits and five requested target RMS changes. It saves all
  720 requests, including failures, and checks selected attacks by independently
  refitting the model. Selection uses training and validation tuning features;
  test samples enter only during evaluation.
- `interval_controls.py` evaluates the source of residuals used to estimate
  interval scale and the choice of balanced poisoning residuals. The 576 rows
  cover 72 splits, two residual limits, two attack directions and two scale
  estimators. Each estimator uses the same tuning/calibration split.
- `unknown_noise.py` checks the posterior identities on 300 random designs and
  evaluates three residual magnitudes over 200 paired synthetic runs. Prediction
  intervals use the Student-t distribution with the updated degrees of freedom.
- `interval_sensitivity.py` varies nominal poisoning rates of 1%, 2.5%, 5%
  and 10% and target centers at three training quantiles under both residual
  limits. It retains all 1,728 requests, including selected feature sets that
  do not allow nonzero balanced residuals. Separate zero-residual injections
  give 864 evaluations. The CSV and 72 compressed case files are written to
  `results/`. Targets can overlap or coincide when feature values are tied.
- `verify_interval_sensitivity.py` independently checks the saved fits,
  intervals, decisions, partitions, constraints and summaries, and compares
  the central 5% results with the earlier experiment.
- `report_interval_sensitivity.py` produces the sensitivity tables and
  descriptive summaries. Rate comparisons use common feasible splits;
  zero-residual controls are reported separately.
- `baseline/` contains the fitting, data loading, splitting and attack routines
  from the original experiment release. `data/README.md` gives dataset credits.

`PROTOCOL.md` records the choices made before running the comparisons. The
five-point method uses a finite feature search and local label optimization;
it does not certify the best feasible attack. Interquartile ranges describe
the retained runs. Repeated splits and requests can share samples.
