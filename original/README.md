# Regression Poisoning Threatens More Than Mean Squared Error

Code and datasets for reproducing the experiments and synthetic illustrations in the paper.

## Run

Use Python 3.12 and run these commands from this folder:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The complete run uses a CPU and the included datasets. After installing dependencies, it requires no downloads, accounts, GPU, or LaTeX installation. The default settings reproduce every experiment and illustration. Running it again regenerates the output files.

## Files

- `experiments/`: experiment code, data loading, and model calculations.
- `data/`: the six datasets and their attribution notices. California Housing is stored as a NumPy file; the other five datasets are read from their original archives.
- `illustrations/`: generators for the four small synthetic examples.
- `reproduce.py`: runs all experiments and figure generators.
- `requirements.txt`: dependency versions.

Results are generated during execution:

| Paper result | Generated files |
|---|---|
| Figure 1: five attacker goals | `output/figures/figure1_a.pdf` through `figure1_f.pdf` |
| Figure 2: lower bound on non-target prediction change | `illustrations/polynomial/` |
| Figure 3: unchanged posterior mean and reduced epistemic uncertainty in Bayesian linear regression | `illustrations/theorem2/` |
| Figure 4: unchanged ridge predictions and wider prediction intervals | `illustrations/proposition1/` |
| Figure 5: real-world prediction intervals and abstention decisions | `output/figures/real_world_assumption_a.pdf` through `real_world_assumption_c.pdf` |
| Figure 6: targeted attacks and non-target prediction changes | `output/targeted_preview/` |
| Figure 7: local-basis illustration | `illustrations/local_basis/` |
| Figure 8: residual diagnostics | `output/figures/real_world_detection.pdf` |
| Table III and synthetic uncertainty experiments | `output/results/uncertainty_rows.csv` and `uncertainty_summary.json` |

`output/results/` contains the other per-run CSV files and JSON summaries, including the experiment on squared training residuals and the bandwidth sensitivity analysis. The illustration directories contain their samples, predictions, numerical checks, and plots. Execution logs are in `output/logs/`. The generated panels use the paper's plotting style; shared labels, panel letters, and captions were added in the paper.

## Experimental settings

The real-world experiments use California Housing, Concrete Strength, Appliances Energy, Seoul Bike, Parkinsons Telemonitoring, and Abalone, with 12 splits per dataset and at most 1,200 samples per split. Training, validation, and test samples are separate; Parkinsons participants are also separated between subsets. Validation samples are divided into tuning and calibration subsets.

The real-world uncertainty attack uses training and tuning samples. It preserves fitted ridge parameters while changing uncertainty estimates computed from training residuals. A training residual is the difference between a training label and its fitted prediction. Calibration and test samples are excluded from attack design. The targeted attack selects one poisoning point using training and tuning samples, then evaluates target and non-target prediction changes on test samples. Root-mean-square (RMS) prediction change compares poisoned and clean predictions; mean squared error (MSE) compares predictions with test labels. Residual diagnostics do not filter training samples.

Random seeds and experiment settings are specified in the code. Keep the included data and dependency versions to reproduce the reported results. Numerical differences can occur across platforms and numerical libraries.

See [dataset sources and attribution](data/THIRD_PARTY_NOTICES.md) for the dataset licenses and preprocessing details. Dataset licenses apply separately from the code license.
