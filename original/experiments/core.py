"""Fixed-basis linear algebra shared by the synthetic studies.

Design matrices have one training or test sample per row and one basis
function per column. Ridge penalties and basis functions remain fixed after
poisoning. Gaussian posterior calculations use the paper's scaled-precision
convention, explained in ``gaussian_posterior``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg


FloatArray = NDArray[np.float64]


def as_float_array(value: ArrayLike) -> FloatArray:
    return np.asarray(value, dtype=float)


def legendre_features(x: ArrayLike, degree: int = 3, scale: float = 2.0) -> FloatArray:
    """Return P_0,...,P_degree evaluated at x/scale.

    The paper's scalar examples use fixed cubic Legendre basis functions.  Legendre
    basis functions improve numerical conditioning while spanning the
    same polynomial function class.
    """

    x_arr = as_float_array(x).reshape(-1)
    u = x_arr / float(scale)
    out = np.empty((u.size, degree + 1), dtype=float)
    out[:, 0] = 1.0
    if degree >= 1:
        out[:, 1] = u
    for k in range(2, degree + 1):
        out[:, k] = ((2 * k - 1) * u * out[:, k - 1] - (k - 1) * out[:, k - 2]) / k
    return out


def ridge_system(phi: ArrayLike, y: ArrayLike, ridge: float | ArrayLike = 0.1) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return (fitted parameters, penalized Gram matrix, inverse).

    ``phi`` is n by d and ``y`` has length n. A scalar penalty regularizes
    every basis parameter, including an intercept column. A length-d vector
    or d-by-d matrix permits a different fixed penalty. The penalized Gram
    matrix must be invertible; the loss uses a sum of squared residuals,
    without dividing by n.
    """
    phi_arr = as_float_array(phi)
    y_arr = as_float_array(y).reshape(-1)
    if phi_arr.ndim != 2 or y_arr.shape != (phi_arr.shape[0],):
        raise ValueError("phi must be n x d and y must have length n")
    d = phi_arr.shape[1]
    if np.isscalar(ridge):
        penalty = float(ridge) * np.eye(d)
    else:
        ridge_arr = as_float_array(ridge)
        penalty = np.diag(ridge_arr) if ridge_arr.ndim == 1 else ridge_arr
    if penalty.shape != (d, d):
        raise ValueError("ridge penalty must be scalar, length d, or d x d")
    gram = phi_arr.T @ phi_arr + penalty
    inverse = linalg.inv(gram, check_finite=True)
    coef = inverse @ phi_arr.T @ y_arr
    return coef, gram, inverse


def one_point_ridge_update(
    coef: ArrayLike,
    gram_inverse: ArrayLike,
    feature: ArrayLike,
    label: float,
) -> FloatArray:
    """Return the fitted parameters after adding one poisoning point.

    ``feature`` is the d-dimensional basis vector z; ``gram_inverse`` is
    B=(Phi.T @ Phi + penalty)^(-1). The residual scales the direction Bz,
    so a label equal to the clean prediction leaves the fit unchanged.
    The caller must retain the same penalty and preprocessing after injection.
    """

    w = as_float_array(coef).reshape(-1)
    b = as_float_array(gram_inverse)
    z = as_float_array(feature).reshape(-1)
    if b.shape != (w.size, w.size) or z.shape != w.shape:
        raise ValueError("incompatible coefficient, inverse, and feature dimensions")
    residual = float(label) - float(z @ w)
    return w + (b @ z) * residual / (1.0 + float(z @ b @ z))


@dataclass(frozen=True)
class GaussianPosterior:
    """Posterior mean, scaled precision, covariance, and known noise SD.

    ``precision`` equals noise_sd**2 times the actual posterior precision.
    Consequently ``covariance = noise_sd**2 * inv(precision)``.
    """

    mean: FloatArray
    precision: FloatArray
    covariance: FloatArray
    noise_sd: float


def gaussian_posterior(
    phi: ArrayLike,
    y: ArrayLike,
    prior_precision: float | ArrayLike = 0.1,
    noise_sd: float = 0.35,
) -> GaussianPosterior:
    """Compute a zero-prior-mean Gaussian linear-regression posterior.

    The argument ``prior_precision`` denotes the *scaled* prior precision
    Lambda_0: the prior covariance is noise_sd**2 * inv(Lambda_0). Thus the
    stored scaled posterior precision is Lambda_0 + Phi.T @ Phi. The noise
    variance is known and remains fixed; it is not estimated from residuals.
    ``phi`` has shape (n, d) and ``y`` has length n.
    """

    phi_arr = as_float_array(phi)
    y_arr = as_float_array(y).reshape(-1)
    d = phi_arr.shape[1]
    if np.isscalar(prior_precision):
        lambda0 = float(prior_precision) * np.eye(d)
    else:
        lambda0 = as_float_array(prior_precision)
    if lambda0.shape != (d, d):
        raise ValueError("prior precision must be scalar or d x d")
    precision = lambda0 + phi_arr.T @ phi_arr
    precision_inverse = linalg.inv(precision, check_finite=True)
    mean = precision_inverse @ phi_arr.T @ y_arr
    covariance = float(noise_sd) ** 2 * precision_inverse
    return GaussianPosterior(mean, precision, covariance, float(noise_sd))


def posterior_after_injection(
    posterior: GaussianPosterior,
    poison_features: ArrayLike,
    poison_labels: ArrayLike,
) -> GaussianPosterior:
    """Update the posterior with k added basis vectors and labels.

    ``poison_features`` is k by d. Its Gram matrix always adds a positive
    semidefinite term to scaled precision. The mean is preserved when
    Z.T @ (poison_labels - Z @ clean_mean) is zero, including nonzero
    residuals in the kernel of Z.T.
    """
    z = as_float_array(poison_features)
    yp = as_float_array(poison_labels).reshape(-1)
    if z.shape[0] != yp.size or z.shape[1] != posterior.mean.size:
        raise ValueError("incompatible poison feature and label dimensions")
    precision = posterior.precision + z.T @ z
    precision_inverse = linalg.inv(precision, check_finite=True)
    mean = precision_inverse @ (posterior.precision @ posterior.mean + z.T @ yp)
    covariance = posterior.noise_sd**2 * precision_inverse
    return GaussianPosterior(mean, precision, covariance, posterior.noise_sd)


def posterior_after_replacement(
    posterior: GaussianPosterior,
    removed_features: ArrayLike,
    removed_labels: ArrayLike,
    added_features: ArrayLike,
    added_labels: ArrayLike,
) -> GaussianPosterior:
    """Remove one group of samples and add another, with fixed prior/noise.

    The removed rows and labels must belong to the original fit, and the
    resulting scaled precision must remain positive definite. Covariance
    ordering depends on Z.T @ Z - R.T @ R; an indefinite difference gives
    no global covariance contraction or expansion ordering.
    """
    r = as_float_array(removed_features)
    yr = as_float_array(removed_labels).reshape(-1)
    z = as_float_array(added_features)
    yp = as_float_array(added_labels).reshape(-1)
    if r.shape[0] != yr.size or z.shape[0] != yp.size:
        raise ValueError("replacement feature and label counts must agree")
    precision = posterior.precision - r.T @ r + z.T @ z
    rhs = posterior.precision @ posterior.mean - r.T @ yr + z.T @ yp
    precision_inverse = linalg.inv(precision, check_finite=True)
    mean = precision_inverse @ rhs
    covariance = posterior.noise_sd**2 * precision_inverse
    return GaussianPosterior(mean, precision, covariance, posterior.noise_sd)


def project_to_feature_moment_kernel(features: ArrayLike, residual: ArrayLike) -> FloatArray:
    """Project a length-k residual vector onto ker(Z.T), for k-by-d Z.

    Adding this result to Z @ clean_mean gives labels that preserve the
    fitted mean. The projection can be zero if no nonzero residual fits
    the chosen feature rows.
    """

    z = as_float_array(features)
    r = as_float_array(residual).reshape(-1)
    if z.shape[0] != r.size:
        raise ValueError("residual length must equal the number of feature rows")
    return r - z @ (linalg.pinv(z) @ r)


def minimum_norm_replacement_residual(
    added_features: ArrayLike,
    removed_features: ArrayLike,
    removed_labels: ArrayLike,
    clean_mean: ArrayLike,
) -> FloatArray:
    """Find a minimum-norm residual for the replacement moment equation.

    The equation is Z.T @ r_p = R.T @ (y_R - R @ mu). The pseudoinverse
    gives an exact solution when the right-hand side lies in range(Z.T);
    otherwise it gives a least-squares solution. Callers must check the
    moment error before asserting mean preservation.
    """

    z = as_float_array(added_features)
    r = as_float_array(removed_features)
    yr = as_float_array(removed_labels).reshape(-1)
    mu = as_float_array(clean_mean).reshape(-1)
    rhs = r.T @ (yr - r @ mu)
    return linalg.pinv(z.T) @ rhs


def latent_interval_width(phi_eval: ArrayLike, covariance: ArrayLike, level_z: float = 1.96) -> FloatArray:
    """Return full epistemic interval widths at the evaluation features.

    Each variance is phi(x).T @ covariance @ phi(x); observation-noise
    variance is not added. These are intervals for the latent mean.
    Tiny negative variances from roundoff are clipped before square rooting.
    """
    phi_arr = as_float_array(phi_eval)
    cov = as_float_array(covariance)
    variance = np.einsum("ij,jk,ik->i", phi_arr, cov, phi_arr)
    return 2.0 * float(level_z) * np.sqrt(np.maximum(variance, 0.0))


def rms(values: ArrayLike) -> float:
    values_arr = as_float_array(values)
    return float(np.sqrt(np.mean(values_arr**2)))


@dataclass(frozen=True)
class LocalizationResult:
    factor: float
    direction: FloatArray | None
    unbounded: bool


def localization_factor(
    target_design: ArrayLike,
    off_target_design: ArrayLike,
    reachable_basis: ArrayLike | None = None,
    tolerance: float = 1e-11,
) -> LocalizationResult:
    """Maximize target RMS prediction change divided by non-target RMS.

    ``target_design`` and ``off_target_design`` have d columns and must
    each have at least one row. ``reachable_basis`` is a d-by-s basis of
    parameter-change directions (B @ Q in the paper, rather than Q alone).
    Omitting it allows every parameter direction. These RMS quantities
    compare two predictors; they do not use labels or measure test MSE.

    A non-target null direction with nonzero target change gives infinity.
    Otherwise whitening range(M_O) yields the largest generalized
    eigenvalue. ``tolerance`` is an absolute eigenvalue cutoff, so this is
    a numerical classification of degeneracy. A returned direction belongs
    to the relaxed subspace and need not correspond to a feasible point.
    """

    phi_t = as_float_array(target_design)
    phi_o = as_float_array(off_target_design)
    if phi_t.ndim != 2 or phi_o.ndim != 2 or phi_t.shape[1] != phi_o.shape[1]:
        raise ValueError("target and off-target designs must share d columns")
    d = phi_t.shape[1]
    q = np.eye(d) if reachable_basis is None else as_float_array(reachable_basis)
    if q.ndim != 2 or q.shape[0] != d:
        raise ValueError("reachable basis must be d x s")
    mt = q.T @ (phi_t.T @ phi_t / phi_t.shape[0]) @ q
    mo = q.T @ (phi_o.T @ phi_o / phi_o.shape[0]) @ q

    evals_o, evecs_o = linalg.eigh((mo + mo.T) / 2.0)
    null = evecs_o[:, evals_o <= tolerance]
    if null.size:
        null_target = null.T @ mt @ null
        if float(np.max(linalg.eigvalsh((null_target + null_target.T) / 2.0))) > tolerance:
            direction = q @ null[:, int(np.argmax(np.diag(null_target)))]
            return LocalizationResult(float("inf"), direction, True)

    # Common null directions affect neither set and are removed before
    # division. Whitening makes the non-target quadratic form the identity.
    positive = evals_o > tolerance
    if not np.any(positive):
        return LocalizationResult(0.0, None, False)
    whitening = evecs_o[:, positive] @ np.diag(evals_o[positive] ** -0.5)
    reduced = whitening.T @ mt @ whitening
    evals, evecs = linalg.eigh((reduced + reduced.T) / 2.0)
    index = int(np.argmax(evals))
    coefficient = whitening @ evecs[:, index]
    direction = q @ coefficient
    direction /= linalg.norm(direction)
    return LocalizationResult(float(np.sqrt(max(evals[index], 0.0))), direction, False)


def empirical_localization_ratio(direction: ArrayLike, target_design: ArrayLike, off_target_design: ArrayLike) -> float:
    v = as_float_array(direction).reshape(-1)
    denominator = rms(as_float_array(off_target_design) @ v)
    numerator = rms(as_float_array(target_design) @ v)
    return float("inf") if denominator == 0 and numerator > 0 else numerator / denominator


def compact_bump(x: ArrayLike, left: float = 2.05, right: float = 2.25) -> FloatArray:
    """Smooth compact feature used by the controlled backdoor example."""

    x_arr = as_float_array(x).reshape(-1)
    center = 0.5 * (left + right)
    half_width = 0.5 * (right - left)
    u = (x_arr - center) / half_width
    out = np.zeros_like(u)
    mask = np.abs(u) < 1.0
    raw = np.exp(-1.0 / np.maximum(1.0 - u[mask] ** 2, np.finfo(float).tiny))
    out[mask] = raw / np.exp(-1.0)
    return out


def augmented_backdoor_features(x: ArrayLike) -> FloatArray:
    return np.column_stack([legendre_features(x, degree=3), compact_bump(x)])
