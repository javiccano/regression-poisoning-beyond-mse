"""Run the experiments and generate their numerical results and figures."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    logs = ROOT / "output/logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", SOURCE_DATE_EPOCH="1789171200", FORCE_SOURCE_DATE="1")
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    commands = [
        ("experiments", ["-m", "experiments.run_position_evidence", "--output-root", "output"]),
        ("targeted", ["-m", "experiments.targeted_bound", "--output-root", "output/targeted_preview"]),
        ("figure1", ["-m", "experiments.manuscript_figure1"]),
        *[(name, [f"illustrations/{name}/generate_example.py"])
          for name in ("polynomial", "local_basis", "theorem2", "proposition1")],
    ]
    for name, args in commands:
        print(f"Running {name}...", flush=True)
        log = logs / f"{name}.log"
        with log.open("w") as handle:
            result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                                    stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{name} failed. See {log}")
    print("Done. Results and plots are in output/ and illustrations/.", flush=True)


if __name__ == "__main__":
    main()
