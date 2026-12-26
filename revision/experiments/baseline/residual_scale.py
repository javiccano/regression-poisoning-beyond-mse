"""Select the defender's residual-scale estimator using trusted tuning samples.

Selection has no access to test samples, the separate calibration samples,
or poisoning points. The chosen feature, rank map and bandwidth stay fixed
when the scale estimator is refitted after injection.
"""

from dataclasses import dataclass

import numpy as np

from .regression_utils import Split, fit_ridge


# Logarithmically spaced candidates on the fixed rank coordinate [-1, 1].
# A constant-scale candidate allows the data to reject local smoothing.
BANDWIDTH_GRID = (0.05, 0.10, 0.20, 0.40, 0.80, 1.60)


@dataclass(frozen=True)
class ScaleChoice:
    kind: str
    axis: int
    bandwidth: float  # zero denotes a constant scale
    tuning_loss: float
    constant_loss: float


def rank_coordinate(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map values to a fixed empirical rank coordinate using clean features.

    The reference is never augmented by poisoning points. ``side='right'``
    assigns equal values the same upper rank, including tied measurements.
    """
    ordered = np.sort(np.asarray(reference, dtype=float))
    rank = np.searchsorted(ordered, np.asarray(values, dtype=float), side="right")
    return 2.0 * (rank + 0.5) / (ordered.size + 1.0) - 1.0


def trusted_partitions(split: Split, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split trusted validation samples into tuning and calibration subsets.

    Keep people separate when group identifiers are present. Selection of
    indices uses neither labels nor test features.
    """
    rng = np.random.default_rng(61031 + seed)
    if split.groups_validation is None:
        order = rng.permutation(len(split.y_validation))
        tuning, calibration = np.array_split(order, 2)
    else:
        groups = rng.permutation(np.unique(split.groups_validation))
        if groups.size < 2:
            raise ValueError("Trusted tuning and calibration need separate groups")
        tuning_groups, _ = np.array_split(groups, 2)
        mask = np.isin(split.groups_validation, tuning_groups)
        tuning, calibration = np.flatnonzero(mask), np.flatnonzero(~mask)
    if min(tuning.size, calibration.size) < 2:
        raise ValueError("Trusted subsets must each contain at least two samples")
    return np.sort(tuning), np.sort(calibration)


def residual_scale(reference_coordinate, reference_residual, query_coordinate,
                   *, bandwidth: float, constant: bool = False,
                   leave_one_out: bool = False) -> np.ndarray:
    """Return local residual SD estimates at one-dimensional query coordinates.

    Reference coordinates and fitted residuals have length n; query
    coordinates have length m. The kernel branch computes the square root
    of a Gaussian Nadaraya-Watson average of squared residuals, rather than
    subtracting a separately estimated local mean. The constant branch
    uses the global second moment. The numerical floor prevents division
    by zero when these scales are used for interval calibration.

    ``leave_one_out`` excludes the corresponding reference residual for
    each query and requires matching arrays; the main held-out selection
    protocol does not use this option.
    """
    reference = np.asarray(reference_coordinate, dtype=float).reshape(-1)
    residual = np.asarray(reference_residual, dtype=float).reshape(-1)
    query = np.asarray(query_coordinate, dtype=float).reshape(-1)
    if constant:
        if leave_one_out:
            raise ValueError("Leave-one-out constant scale is not used by this protocol")
        second_moment = np.full(query.size, np.mean(residual**2))
    else:
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("Kernel bandwidth must be finite and positive")
        log_weight = -0.5 * ((query[:, None] - reference[None, :]) / bandwidth)**2
        if leave_one_out:
            if query.size != reference.size or not np.allclose(query, reference):
                raise ValueError("Leave-one-out queries must match reference samples")
            np.fill_diagonal(log_weight, -np.inf)
        # Row normalization avoids underflow without changing the estimator.
        log_weight -= np.max(log_weight, axis=1, keepdims=True)
        weight = np.exp(log_weight)
        second_moment = (weight @ residual**2) / np.sum(weight, axis=1)
    # This is a floor on variance, applied before taking the square root.
    floor = max(float(np.median(residual**2)) * 1e-6, 1e-12)
    return np.sqrt(np.maximum(second_moment, floor))


def select_scale(split: Split, tuning: np.ndarray) -> ScaleChoice:
    """Minimize held-out squared-residual prediction loss before any attack.

    Each candidate estimates E[r^2 | u] from clean training residuals; its
    loss is the mean squared difference from squared residuals on the trusted
    tuning subset. A constant is preferred in a numerical tie, followed by
    larger bandwidths and lower feature indices.
    """
    model = fit_ridge(split.x_train, split.y_train, len(split.y_train))
    residual = split.y_train - model.predict(split.x_train)
    tuning_residual = split.y_validation[tuning] - model.predict(split.x_validation[tuning])
    squared = tuning_residual**2
    constant_loss = float(np.mean((squared - np.mean(residual**2))**2))
    # The constant estimator has no feature. Its attack target is defined on
    # the most finely measured training feature, with index tie breaking.
    fallback_axis = int(np.argmax([np.unique(x).size for x in split.x_train.T]))
    selected = ScaleChoice("constant", fallback_axis, 0.0, constant_loss, constant_loss)
    tolerance = 1e-12 * max(constant_loss, 1e-12)
    for bandwidth in reversed(BANDWIDTH_GRID):
        for axis in range(split.x_train.shape[1]):
            reference = split.x_train[:, axis]
            if np.unique(reference).size < 2:
                continue
            u_train = rank_coordinate(reference, reference)
            u_tuning = rank_coordinate(split.x_validation[tuning, axis], reference)
            prediction = residual_scale(u_train, residual, u_tuning, bandwidth=bandwidth)**2
            loss = float(np.mean((squared - prediction)**2))
            if loss < selected.tuning_loss - tolerance:
                selected = ScaleChoice("kernel", axis, bandwidth, loss, constant_loss)
    return selected
