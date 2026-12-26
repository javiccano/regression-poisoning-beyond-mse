# Regression Poisoning Threatens More Than Mean Squared Error

Javier Carnerero-Cano, Luis Muñoz-González, and Emil C. Lupu

Regression poisoning can affect individual predictions, uncertainty estimates, and the decisions made using them. We study which of these effects can occur independently in regression with fixed basis functions.

## Explore the results

Start with [the synthetic basis example](examples/synthetic_selectivity.ipynb) to see how basis functions affect selectivity and the lower bound. The sliders change the polynomial degree and the width of the local basis function while keeping the training and test samples from Figures 2 and 7 fixed.

**[Create a Codespace for the notebook](https://codespaces.new/javiccano/regression-poisoning-beyond-mse-code/tree/main)**. Set **Editor preference** to **JupyterLab** in [Codespaces settings](https://github.com/settings/codespaces) to open the notebook directly. Choose the **2-core** machine. The synthetic notebook opens when JupyterLab starts. Choose **Run All Cells** from the **Run** menu once to activate both sliders.

For an existing workspace, choose **Open in > JupyterLab** from [Your codespaces](https://github.com/codespaces). JupyterLab and the notebook dependencies are installed in the Codespace. A free GitHub account with repository access and [included Codespaces usage](https://docs.github.com/en/codespaces/troubleshooting/troubleshooting-included-usage) is sufficient. Keep paid Codespaces usage disabled to stay within the free allowance, and stop the workspace when you finish.

The [results notebook](examples/explore_results.ipynb) uses saved runs on six datasets. You can view both notebooks on GitHub or run them in Codespaces or locally.

- **Prediction intervals and abstention.** Compare clean and poisoned test mean squared error (MSE) with changes in interval widths and in how often the system withholds predictions. See what changes when the interval scale is estimated from trusted tuning samples.
- **Target and non-target predictions.** Compare one-point and five-point injections on the same splits. The lower bound shows how small the non-target change can be for a given target change.

## Set up the Python environment

Use Python 3.12 and run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r original/requirements.txt
```

To explore the notebooks locally, install JupyterLab and ipywidgets in the same environment.

```sh
python -m pip install jupyterlab ipywidgets
python -m jupyterlab examples/
```

Open the synthetic notebook and run all cells once. Both sliders then update the plots and lower-bound table.

## Reproduce the paper

With the Python environment active, run the full experiment suite.

```sh
python reproduce.py
```

The six datasets are included, and the scripts run offline on a CPU after installation. Each run creates a directory under `reproduced/` with plots, tables, per-run results, and `verification.json`.

The verification compares 44 CSV and JSON files against the saved runs. Counts and categorical outcomes must match exactly. Numerical comparisons use relative and absolute tolerances of `1e-10` and `1e-12`. The sensitivity check independently refits the models and checks the intervals and abstention decisions.

## Code and datasets

- [Data loaders and experiment code](original/experiments) for the figures and the initial experiments.
- [Additional experiments](revision/experiments) for the one-point and five-point comparison, trusted residuals, unknown noise variance, and sensitivity to the poisoning rate and target location. The [experiment protocol](revision/experiments/PROTOCOL.md) gives the settings for these comparisons.
- [Saved results](reference_results) for all experiments, including the files read by the notebook.

We use California Housing, Concrete Strength, Appliances Energy, Seoul Bike, Parkinsons Telemonitoring, and Abalone. The [dataset notices](original/data/THIRD_PARTY_NOTICES.md) give the sources, preprocessing, and attribution. The code uses the [Apache License 2.0](LICENSE). The datasets retain their respective licenses.

## Find a figure or table

These paths are relative to the generated run directory. The paper's LaTeX adds the captions, shared labels, and panel letters.

| Result | Generated files |
| --- | --- |
| Fig. 1, attacker goals | `original/output/figures/figure1_a.pdf` through `figure1_f.pdf` |
| Fig. 2, lower bound on non-target prediction change | `original/illustrations/polynomial/` |
| Fig. 3, posterior-mean predictions and epistemic uncertainty | `original/illustrations/theorem2/` |
| Fig. 4, fitted ridge predictions and prediction intervals | `original/illustrations/proposition1/` |
| Fig. 5, test MSE, prediction intervals and abstention | `original/output/figures/real_world_assumption_a.pdf` through `real_world_assumption_c.pdf` and `original/output/results/real_world_*.csv` |
| Fig. 6, target and non-target prediction changes | `original/output/targeted_preview/` |
| Figs. 7 and 8, local basis example and residual tests | `original/illustrations/local_basis/` and `original/output/figures/real_world_detection.pdf` |
| Table II, injection and replacement with known noise variance | `original/output/results/uncertainty_rows.csv` and `uncertainty_summary.json` |
| Section V.B, squared training residuals | `original/output/results/assumption_violation_rows.csv` and `assumption_violation_summary.json` |
| Tables IV–VI, one versus five poisoning points, trusted-data control and inferred noise variance | `revision/revision_results_tables.tex` and `revision/experiments/results/` |
| Tables VII–VIII, sensitivity to poisoning rate and target location | `revision/interval_sensitivity_tables.tex` and `revision/experiments/results/interval_sensitivity.csv` |
