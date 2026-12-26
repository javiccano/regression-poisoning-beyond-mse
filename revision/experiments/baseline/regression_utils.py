"""Offline data splits and ridge fitting for the real-world uncertainty study.

The target/non-target experiment shares splitting, but defines its own ridge
fit to regularize the intercept as required by its theorem comparison.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import Ridge

from .real_world_datasets import RegressionDataset


FloatArray = NDArray[np.float64]
PUBLIC_RUN_COUNT = 12


@dataclass(frozen=True)
class Split:
    """Standardized features/labels plus source-row and optional person IDs.

    Each feature array is n_split by p. Validation is further partitioned
    into trusted tuning and calibration samples by ``trusted_partitions``.
    Source indices refer to the loaded dataset, before row subsampling.
    """

    x_train: FloatArray
    y_train: FloatArray
    x_validation: FloatArray
    y_validation: FloatArray
    x_test: FloatArray
    y_test: FloatArray
    groups_train: NDArray[np.int64] | None = None
    groups_validation: NDArray[np.int64] | None = None
    groups_test: NDArray[np.int64] | None = None
    train_indices: NDArray[np.int64] | None = None
    validation_indices: NDArray[np.int64] | None = None
    test_indices: NDArray[np.int64] | None = None
    split_kind: str = "random"


@dataclass(frozen=True)
class LinearPredictor:
    coefficient: FloatArray
    intercept: float

    def predict(self, x: FloatArray) -> FloatArray:
        return np.asarray(x, dtype=float) @ self.coefficient + self.intercept


def _seed_for(*values: object) -> int:
    payload = "|".join(map(str, values)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


def _standardize(train: FloatArray, *others: FloatArray) -> tuple[FloatArray, ...]:
    """Fit standardization on clean training features and reuse it elsewhere."""
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    scale[scale < 1e-12] = 1.0
    return tuple((part - mean) / scale for part in (train, *others))


def make_split(
    dataset: RegressionDataset,
    seed: int,
    max_rows: int = 1200,
) -> Split:
    """Create offline random 60/20/20 splits with a maximum sample count.

    For grouped datasets, people are assigned to partitions first and rows
    are then sampled within each partition; a small pool can give fewer
    rows than requested. For other datasets, one permutation supplies the
    capped sample and all partitions. Feature and label scaling use only
    clean training samples and are retained after poisoning. Separate seeds
    can reuse source samples, so repeated runs are not independent datasets.
    """

    n = dataset.x.shape[0]
    count = min(n, max_rows)
    split_kind = "random"
    if dataset.groups is not None:
        split_kind = "group"
        rng = np.random.default_rng(_seed_for(dataset.name, seed, "group-split"))
        unique_groups = rng.permutation(np.unique(dataset.groups))
        train_group_end = max(1, int(math.floor(0.60 * unique_groups.size)))
        validation_group_end = max(train_group_end + 1, int(math.floor(0.80 * unique_groups.size)))
        validation_group_end = min(validation_group_end, unique_groups.size - 1)
        group_blocks = (
            unique_groups[:train_group_end],
            unique_groups[train_group_end:validation_group_end],
            unique_groups[validation_group_end:],
        )
        target_counts = (
            int(math.floor(0.60 * count)),
            int(math.floor(0.20 * count)),
            count - int(math.floor(0.60 * count)) - int(math.floor(0.20 * count)),
        )
        index_blocks: list[NDArray[np.int64]] = []
        for label, block, target_count in zip(("train", "validation", "test"), group_blocks, target_counts):
            pool = np.flatnonzero(np.isin(dataset.groups, block))
            chosen = np.random.default_rng(_seed_for(dataset.name, seed, label)).permutation(pool)
            index_blocks.append(chosen[: min(target_count, chosen.size)])
        train_indices, validation_indices, test_indices = index_blocks
    else:
        # Source timestamps do not determine the split in this offline study.
        indices = np.random.default_rng(_seed_for(dataset.name, seed, "split")).permutation(n)[:count]
        n_train = int(math.floor(0.60 * count))
        n_validation = int(math.floor(0.20 * count))
        train_indices = indices[:n_train]
        validation_indices = indices[n_train : n_train + n_validation]
        test_indices = indices[n_train + n_validation :]

    x_train = dataset.x[train_indices].astype(float, copy=True)
    x_validation = dataset.x[validation_indices].astype(float, copy=True)
    x_test = dataset.x[test_indices].astype(float, copy=True)
    y_train = dataset.y[train_indices].astype(float, copy=True)
    y_validation = dataset.y[validation_indices].astype(float, copy=True)
    y_test = dataset.y[test_indices].astype(float, copy=True)
    x_train, x_validation, x_test = _standardize(x_train, x_validation, x_test)
    y_mean = float(np.mean(y_train))
    y_scale = float(np.std(y_train)) or 1.0
    return Split(
        x_train,
        (y_train - y_mean) / y_scale,
        x_validation,
        (y_validation - y_mean) / y_scale,
        x_test,
        (y_test - y_mean) / y_scale,
        None if dataset.groups is None else dataset.groups[train_indices],
        None if dataset.groups is None else dataset.groups[validation_indices],
        None if dataset.groups is None else dataset.groups[test_indices],
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(validation_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
        split_kind,
    )


def fit_ridge(x: FloatArray, y: FloatArray, clean_count: int) -> LinearPredictor:
    """Fit ridge with fixed alpha=1 and an unregularized intercept.

    The penalty is not rescaled by the number of added poisoning points.
    ``clean_count`` is retained for API compatibility and has no effect.
    Mean preservation requires zero feature-residual and residual-sum
    moments, which is why the attack includes a column of ones in Z.
    """
    del clean_count
    model = Ridge(alpha=1.0, fit_intercept=True, solver="svd")
    model.fit(x, y)
    return LinearPredictor(np.asarray(model.coef_, dtype=float), float(model.intercept_))
