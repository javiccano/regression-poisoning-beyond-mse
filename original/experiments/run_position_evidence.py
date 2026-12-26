"""Regenerate the synthetic and real-world uncertainty evidence.

This command writes per-run CSV files, summary JSON, and generated figures
under --output-root. This module exports the combined objective atlas.
The standalone ``manuscript_figure1`` exporter regenerates its six manuscript
panels and is invoked by ``reproduce.py``.
The target/non-target experiment and theorem/proposition illustrations also
have separate generators. Use the repository reproduction command for the
complete set of experiments and figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .assumption_violation import run_study
from .objective_atlas import make_atlas_figure, run_atlas
from .real_world_assumption import run_real_world_study
from .uncertainty_study import make_uncertainty_figure, run_uncertainty_study, summarize_rows


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    """Run the fixed manuscript settings and overwrite this output directory.

    For an independent comparison with retained evidence, choose a separate
    --output-root. Each synthetic study uses 200 paired seeds; the real-world
    study uses its declared default dataset/split/sensitivity grid.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    args = parser.parse_args()
    result_dir = args.output_root / "results"
    figure_dir = args.output_root / "figures"
    table_dir = args.output_root / "tables"
    for directory in (result_dir, figure_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    atlas_rows, atlas_summary = run_atlas(seeds=200)
    pd.DataFrame(atlas_rows).to_csv(result_dir / "objective_atlas_rows.csv", index=False, float_format="%.17g")
    _write_json(result_dir / "objective_atlas_summary.json", atlas_summary)
    make_atlas_figure(figure_dir / "figure1_objective_atlas_with_assumption.pdf", seed=0)

    uncertainty_rows, curves = run_uncertainty_study(seeds=200)
    pd.DataFrame(uncertainty_rows).to_csv(result_dir / "uncertainty_rows.csv", index=False, float_format="%.17g")
    _write_json(result_dir / "uncertainty_curves.json", curves)
    _write_json(result_dir / "uncertainty_summary.json", summarize_rows(uncertainty_rows))
    make_uncertainty_figure(figure_dir / "uncertainty_acquisition_diagnostic.pdf", curves)

    assumption_rows, assumption_summary = run_study(seeds=200)
    pd.DataFrame(assumption_rows).to_csv(
        result_dir / "assumption_violation_rows.csv", index=False, float_format="%.17g"
    )
    _write_json(result_dir / "assumption_violation_summary.json", assumption_summary)

    run_real_world_study(args.output_root)


if __name__ == "__main__":
    main()
