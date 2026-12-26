"""Load the six real-world regression datasets used in the experiments.

The datasets are California Housing, Concrete Strength, Appliances Energy,
Seoul Bike, Parkinsons Telemonitoring, and Abalone. California Housing is
loaded from the included NumPy file; the other datasets are read directly
from their original UCI ZIP archives. The loader applies the preprocessing
used in the paper before training, validation, and test samples are selected.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.datasets import fetch_california_housing


FloatArray = NDArray[np.float64]
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


ARCHIVES = {
    "abalone": {
        "filename": "abalone.zip",
        "url": "https://archive.ics.uci.edu/static/public/1/abalone.zip",
        "sha256": "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4",
    },
    "parkinsons": {
        "filename": "parkinsons_telemonitoring.zip",
        "url": "https://archive.ics.uci.edu/static/public/189/parkinsons+telemonitoring.zip",
        "sha256": "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df",
    },
    "concrete": {
        "filename": "concrete_strength.zip",
        "url": "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
        "sha256": "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
    },
    "appliances": {
        "filename": "appliances_energy.zip",
        "url": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
        "sha256": "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    },
    "seoul": {
        "filename": "seoul_bike.zip",
        "url": "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip",
        "sha256": "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    },
}


@dataclass(frozen=True)
class RegressionDataset:
    name: str
    x: FloatArray
    y: FloatArray
    feature_names: tuple[str, ...]
    # Source provenance only: both studies use offline random splits.
    temporal: bool
    provenance: str
    groups: NDArray[np.int64] | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_snapshot_sha256(key: str) -> str:
    """Return the stored integrity value for the included California snapshot."""
    if key != "california":
        raise ValueError(f"No processed snapshot is needed for {key!r}")
    return "b8423e6367b04d1cee02470782bed0e346047f2396980419e958891e193c305b"


def ensure_archive(key: str, allow_download: bool = False) -> Path:
    spec = ARCHIVES[key]
    path = RAW_DIR / str(spec["filename"])
    if not path.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"missing {path}; rerun with --download to retrieve the checksum-pinned UCI archive"
            )
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(str(spec["url"]), path)
    actual = sha256_file(path)
    if actual != spec["sha256"]:
        raise ValueError(f"checksum mismatch for {path}: expected {spec['sha256']}, got {actual}")
    return path


def _zip_member(key: str, member: str, allow_download: bool) -> bytes:
    with zipfile.ZipFile(ensure_archive(key, allow_download)) as archive:
        return archive.read(member)


def _frame_dataset(
    name: str,
    frame: pd.DataFrame,
    target: str,
    *,
    temporal: bool,
    provenance: str,
) -> RegressionDataset:
    x_frame = frame.drop(columns=[target])
    x = x_frame.to_numpy(dtype=float)
    y = frame[target].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{name} contains non-finite values after preprocessing")
    return RegressionDataset(name, x, y, tuple(map(str, x_frame.columns)), temporal, provenance)


def load_california(allow_download: bool = False) -> RegressionDataset:
    snapshot = PROCESSED_DIR / "california.npz"
    if snapshot.exists():
        expected = expected_snapshot_sha256("california")
        actual = sha256_file(snapshot)
        if actual != expected:
            raise ValueError(
                f"checksum mismatch for {snapshot}: expected {expected}, got {actual}"
            )
        with np.load(snapshot, allow_pickle=False) as data:
            return RegressionDataset(
                "California",
                data["x"].astype(float),
                data["y"].astype(float),
                tuple(data["feature_names"].astype(str).tolist()),
                False,
                "scikit-learn fetch_california_housing snapshot",
            )
    if not allow_download:
        raise FileNotFoundError(f"missing {snapshot}; rerun dataset preparation with --download")
    bunch = fetch_california_housing(download_if_missing=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        snapshot,
        x=np.asarray(bunch.data, dtype=float),
        y=np.asarray(bunch.target, dtype=float),
        feature_names=np.asarray(bunch.feature_names, dtype="U64"),
    )
    return RegressionDataset(
        "California",
        np.asarray(bunch.data, dtype=float),
        np.asarray(bunch.target, dtype=float),
        tuple(map(str, bunch.feature_names)),
        False,
        "scikit-learn fetch_california_housing snapshot",
    )


def load_concrete(allow_download: bool = False) -> RegressionDataset:
    payload = _zip_member("concrete", "Concrete_Data.xls", allow_download)
    frame = pd.read_excel(io.BytesIO(payload))
    frame.columns = [f"x{i}" for i in range(8)] + ["strength"]
    return _frame_dataset(
        "Concrete", frame, "strength", temporal=False, provenance="UCI Concrete Compressive Strength (id 165)"
    )


def load_appliances(allow_download: bool = False) -> RegressionDataset:
    payload = _zip_member("appliances", "energydata_complete.csv", allow_download)
    frame = pd.read_csv(io.BytesIO(payload))
    timestamps = pd.to_datetime(frame.pop("date"), errors="raise")
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered_timestamps = timestamps.iloc[order].reset_index(drop=True)
    if ordered_timestamps.duplicated().any():
        raise ValueError("Appliances contains duplicate timestamps")
    frame = frame.iloc[order].reset_index(drop=True)
    # rv1 and rv2 are synthetic random columns; dropping them gives the 25
    # real-valued predictors reported in the paper's public-task table.
    frame = frame.drop(columns=["rv1", "rv2"]).rename(columns={"Appliances": "target"})
    return _frame_dataset(
        "Appliances", frame, "target", temporal=True, provenance="UCI Appliances Energy Prediction (id 374)"
    )


def load_seoul(allow_download: bool = False) -> RegressionDataset:
    payload = _zip_member("seoul", "SeoulBikeData.csv", allow_download)
    frame = pd.read_csv(io.BytesIO(payload), encoding="cp1252")
    timestamps = pd.to_datetime(frame["Date"], dayfirst=True, errors="raise") + pd.to_timedelta(
        frame["Hour"], unit="h"
    )
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    ordered_timestamps = timestamps.iloc[order].reset_index(drop=True)
    if ordered_timestamps.duplicated().any():
        raise ValueError("Seoul Bike contains duplicate hourly timestamps")
    frame = frame.iloc[order].reset_index(drop=True)
    dates = pd.to_datetime(frame.pop("Date"), dayfirst=True)
    target = frame.pop("Rented Bike Count").astype(float)
    hour = frame.pop("Hour").astype(float)
    engineered = pd.DataFrame(
        {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "month_sin": np.sin(2.0 * np.pi * dates.dt.month / 12.0),
            "month_cos": np.cos(2.0 * np.pi * dates.dt.month / 12.0),
        }
    )
    weekdays = pd.get_dummies(dates.dt.dayofweek, prefix="weekday", dtype=float)
    categories = pd.get_dummies(frame[["Seasons", "Holiday", "Functioning Day"]], dtype=float)
    numeric = frame.drop(columns=["Seasons", "Holiday", "Functioning Day"]).astype(float)
    design = pd.concat(
        [engineered.reset_index(drop=True), weekdays.reset_index(drop=True), numeric.reset_index(drop=True), categories],
        axis=1,
    )
    design["target"] = target.to_numpy()
    return _frame_dataset(
        "Seoul Bike", design, "target", temporal=True, provenance="UCI Seoul Bike Sharing Demand (id 560)"
    )


def load_abalone(allow_download: bool = False) -> RegressionDataset:
    payload = _zip_member("abalone", "abalone.data", allow_download)
    columns = ["sex", "length", "diameter", "height", "whole", "shucked", "viscera", "shell", "rings"]
    frame = pd.read_csv(io.BytesIO(payload), header=None, names=columns)
    sex = pd.get_dummies(frame.pop("sex"), prefix="sex", dtype=float)
    frame = pd.concat([sex, frame], axis=1)
    return _frame_dataset("Abalone", frame, "rings", temporal=False, provenance="UCI Abalone (id 1)")


def load_parkinsons(allow_download: bool = False) -> RegressionDataset:
    payload = _zip_member("parkinsons", "parkinsons_updrs.data", allow_download)
    frame = pd.read_csv(io.BytesIO(payload))
    # Retain the subject identifier solely for group-respecting splits.  It is
    # removed from the feature matrix together with the alternate outcome.
    groups = frame["subject#"].to_numpy(dtype=np.int64)
    frame = frame.drop(columns=["subject#", "total_UPDRS"]).rename(columns={"motor_UPDRS": "target"})
    dataset = _frame_dataset(
        "Parkinsons", frame, "target", temporal=False, provenance="UCI Parkinsons Telemonitoring (id 189)"
    )
    return RegressionDataset(
        dataset.name,
        dataset.x,
        dataset.y,
        dataset.feature_names,
        dataset.temporal,
        dataset.provenance,
        groups,
    )


LOADERS = {
    "california": load_california,
    "concrete": load_concrete,
    "appliances": load_appliances,
    "seoul": load_seoul,
    "parkinsons": load_parkinsons,
    "abalone": load_abalone,
}


def load_dataset(key: str, allow_download: bool = False) -> RegressionDataset:
    try:
        return LOADERS[key](allow_download)
    except KeyError as error:
        raise ValueError(f"unknown dataset {key!r}; choose from {sorted(LOADERS)}") from error


def prepare_all(allow_download: bool) -> dict[str, object]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for key in LOADERS:
        dataset = load_dataset(key, allow_download)
        snapshot = PROCESSED_DIR / f"{key}.npz"
        np.savez_compressed(
            snapshot,
            x=dataset.x,
            y=dataset.y,
            feature_names=np.asarray(dataset.feature_names, dtype="U128"),
        )
        rows.append(
            {
                "key": key,
                "name": dataset.name,
                "rows": int(dataset.x.shape[0]),
                "features": int(dataset.x.shape[1]),
                "temporal": dataset.temporal,
                "provenance": dataset.provenance,
                "snapshot": str(snapshot.relative_to(ROOT)),
                "snapshot_sha256": sha256_file(snapshot),
            }
        )
    manifest = {
        "archives": ARCHIVES,
        "datasets": rows,
        "preprocessing_version": 1,
    }
    (PROCESSED_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and materialize the pinned real-world datasets.")
    parser.add_argument("--download", action="store_true", help="download missing UCI/California data")
    parser.add_argument("--prepare", action="store_true", help="rewrite processed snapshots and their manifest")
    args = parser.parse_args()
    # Preparation rewrites reference snapshots; normal experiments load the
    # pinned California snapshot and parse the other five raw UCI archives.
    if args.prepare:
        rows = prepare_all(args.download)["datasets"]
    else:
        rows = []
        for key in LOADERS:
            dataset = load_dataset(key, args.download)
            rows.append({"name": dataset.name, "rows": dataset.x.shape[0], "features": dataset.x.shape[1]})
    for row in rows:
        print(f"{row['name']}: {row['rows']} rows, {row['features']} features")


if __name__ == "__main__":
    main()
