"""Reproduce the original and additional experiments for the paper."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd


ROOT = Path(__file__).resolve().parent
REFERENCE_COUNTS = {"original": 34, "revision": 10}
REVISION_SCRIPTS = (
    "compare_injection_budgets.py",
    "interval_controls.py",
    "unknown_noise.py",
    "interval_sensitivity.py",
    "verify_interval_sensitivity.py",
    "report_results.py",
    "report_interval_sensitivity.py",
)
RTOL = 1e-10
ATOL = 1e-12


def compare_json(expected, actual, label):
    """Match categorical results exactly and allow numerical roundoff."""
    if type(expected) is not type(actual):
        raise AssertionError(f"{label} changed type")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f"{label} changed fields")
        for key in expected:
            compare_json(expected[key], actual[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f"{label} changed length")
        for index, (before, after) in enumerate(zip(expected, actual)):
            compare_json(before, after, f"{label}[{index}]")
    elif isinstance(expected, float):
        both_nan = math.isnan(expected) and math.isnan(actual)
        if not (both_nan or math.isclose(expected, actual, rel_tol=RTOL, abs_tol=ATOL)):
            raise AssertionError(f"{label}: expected {expected}, reproduced {actual}")
    elif expected != actual:
        raise AssertionError(f"{label}: expected {expected!r}, reproduced {actual!r}")


def verify_results(run_directory):
    """Check all deposited numerical files against the regenerated files."""
    comparisons = {}
    for study, count in REFERENCE_COUNTS.items():
        reference = ROOT / "reference_results" / study
        files = sorted(path for path in reference.rglob("*") if path.suffix in (".csv", ".json"))
        if len(files) != count:
            raise RuntimeError(f"Expected {count} reference results in {reference}, found {len(files)}.")
        compared = []
        for expected in files:
            relative = expected.relative_to(reference)
            actual = run_directory / study / relative
            try:
                if expected.suffix == ".json":
                    compare_json(json.loads(expected.read_text()), json.loads(actual.read_text()), str(relative))
                else:
                    before = pd.read_csv(expected, float_precision="round_trip")
                    after = pd.read_csv(actual, float_precision="round_trip")
                    floats = before.select_dtypes(include="floating").columns
                    pd.testing.assert_frame_equal(
                        before.drop(columns=floats), after.drop(columns=floats), check_exact=True
                    )
                    pd.testing.assert_index_equal(before.columns, after.columns)
                    pd.testing.assert_frame_equal(
                        before[floats], after[floats], check_exact=False, rtol=RTOL, atol=ATOL
                    )
            except (AssertionError, OSError, ValueError) as error:
                raise RuntimeError(f"Result comparison failed for {study}/{relative}: {error}") from error
            compared.append(relative.as_posix())
        comparisons[study] = compared
    return comparisons


def main():
    output = ROOT / "reproduced"
    output.mkdir(exist_ok=True)
    run_directory = Path(tempfile.mkdtemp(prefix="run-", dir=output))
    print(f"Writing outputs to {run_directory}", flush=True)

    original = run_directory / "original"
    original.mkdir()
    for folder in ("data", "experiments"):
        shutil.copytree(ROOT / "original" / folder, original / folder)
    shutil.copyfile(ROOT / "original/reproduce.py", original / "reproduce.py")
    for generator in (ROOT / "original/illustrations").glob("*/generate_example.py"):
        target = original / generator.relative_to(ROOT / "original")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(generator, target)

    revision = run_directory / "revision/experiments"
    shutil.copytree(
        ROOT / "revision/experiments", revision,
        ignore=shutil.ignore_patterns("results", "__pycache__", "raw", "processed"),
    )
    for folder in ("raw", "processed"):
        shutil.copytree(original / "data" / folder, revision / "data" / folder)

    env = os.environ | {
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(run_directory / "matplotlib"),
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    subprocess.run([sys.executable, "reproduce.py"], cwd=original, env=env, check=True)

    logs = revision / "logs"
    logs.mkdir()
    for script in REVISION_SCRIPTS:
        print(f"Running {script}...", flush=True)
        log = logs / f"{Path(script).stem}.log"
        with log.open("w") as stream:
            completed = subprocess.run(
                [sys.executable, script], cwd=revision, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        if completed.returncode:
            raise SystemExit(f"{script} failed. See {log}")

    comparisons = verify_results(run_directory)
    sensitivity = json.loads((revision / "results/interval_sensitivity_verification.json").read_text())
    report = {
        "reference_comparisons": comparisons,
        "relative_tolerance": RTOL,
        "absolute_tolerance": ATOL,
        "sensitivity_checks": sensitivity["checks"],
        "sensitivity_failures": sensitivity["verification_failure_count"],
    }
    (run_directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {sum(map(len, comparisons.values()))} numerical files. See {run_directory / 'verification.json'}.", flush=True)


if __name__ == "__main__":
    main()
