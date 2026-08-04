"""Shared observation-scale mapping and predictive scoring utilities.

The simulator produces spike counts, whereas the author-supplied Menz data are
reported on a different response scale.  This module estimates one affine
mapping shared by all frequencies and propagates both experimental SEM and
Monte Carlo uncertainty into the Gaussian observation likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.stats import norm


_VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class ObservationFit:
    """Maximum-likelihood parameters for a shared affine observation map."""

    slope: float
    intercept: float
    tau: float
    nll: float
    success: bool
    message: str
    n_points: int


@dataclass(frozen=True)
class ObservationPrediction:
    """Predictive mean and variance on the experimental response scale."""

    mean: NDArray[np.float64]
    variance: NDArray[np.float64]


@dataclass(frozen=True)
class PredictionDiagnostics:
    """Point and interval diagnostics for held-out predictions."""

    rmse: float
    standardized_residuals: NDArray[np.float64]
    coverage: float
    interval_lower: NDArray[np.float64]
    interval_upper: NDArray[np.float64]


def _as_vector(name: str, values: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validated_inputs(
    y: ArrayLike,
    model_mean: ArrayLike,
    sem: ArrayLike,
    sim_se: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    arrays = (
        _as_vector("y", y),
        _as_vector("model_mean", model_mean),
        _as_vector("sem", sem),
        _as_vector("sim_se", sim_se),
    )
    sizes = {array.size for array in arrays}
    if len(sizes) != 1:
        raise ValueError("y, model_mean, sem, and sim_se must have equal lengths")
    if np.any(arrays[2] < 0.0) or np.any(arrays[3] < 0.0):
        raise ValueError("sem and sim_se must be non-negative")
    return arrays


def observation_variance(
    sem: ArrayLike,
    sim_se: ArrayLike,
    slope: float,
    tau: float,
) -> NDArray[np.float64]:
    """Return ``SEM^2 + slope^2 * SE_sim^2 + tau^2``."""

    sem_array = _as_vector("sem", sem)
    sim_se_array = _as_vector("sim_se", sim_se)
    if sem_array.size != sim_se_array.size:
        raise ValueError("sem and sim_se must have equal lengths")
    if np.any(sem_array < 0.0) or np.any(sim_se_array < 0.0):
        raise ValueError("sem and sim_se must be non-negative")
    if not np.isfinite(slope) or slope < 0.0:
        raise ValueError("slope must be finite and non-negative")
    if not np.isfinite(tau) or tau < 0.0:
        raise ValueError("tau must be finite and non-negative")
    variance = sem_array**2 + slope**2 * sim_se_array**2 + tau**2
    return np.maximum(variance, _VARIANCE_FLOOR)


def gaussian_nll(
    y: ArrayLike,
    model_mean: ArrayLike,
    sem: ArrayLike,
    sim_se: ArrayLike,
    slope: float,
    intercept: float,
    tau: float,
) -> float:
    """Gaussian negative log-likelihood for the shared observation model."""

    y_array, model_array, sem_array, sim_se_array = _validated_inputs(
        y, model_mean, sem, sim_se
    )
    if not np.isfinite(intercept):
        raise ValueError("intercept must be finite")
    variance = observation_variance(sem_array, sim_se_array, slope, tau)
    mean = intercept + slope * model_array
    return float(
        0.5
        * np.sum(np.log(2.0 * np.pi * variance) + (y_array - mean) ** 2 / variance)
    )


def _model_scale(model_mean: NDArray[np.float64]) -> float:
    scale = float(np.std(model_mean))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return 1.0
    return scale


def fit_shared_observation_model(
    y: ArrayLike,
    model_mean: ArrayLike,
    sem: ArrayLike,
    sim_se: ArrayLike,
) -> ObservationFit:
    """Fit one non-negative affine mapping shared across all supplied points."""

    y_array, model_array, sem_array, sim_se_array = _validated_inputs(
        y, model_mean, sem, sim_se
    )
    if y_array.size < 2:
        raise ValueError("at least two observations are required")

    # Optimise on a standardized simulator scale.  This makes the result
    # invariant to arbitrary changes in the simulator's count units.
    scale = _model_scale(model_array)
    model_scaled = model_array / scale
    sim_se_scaled = sim_se_array / scale

    design = np.column_stack([model_scaled, np.ones_like(model_scaled)])
    coefficient, intercept = np.linalg.lstsq(design, y_array, rcond=None)[0]
    coefficient = max(float(coefficient), 0.0)
    intercept = float(intercept)
    residual_sd = float(np.std(y_array - (intercept + coefficient * model_scaled)))
    sem_scale = float(np.median(sem_array))
    tau_starts = (0.0, max(sem_scale, _VARIANCE_FLOOR), max(residual_sd, sem_scale))

    def objective(parameters: NDArray[np.float64]) -> float:
        coefficient_scaled, current_intercept, current_tau = parameters
        variance = observation_variance(
            sem_array, sim_se_scaled, coefficient_scaled, current_tau
        )
        mean = current_intercept + coefficient_scaled * model_scaled
        return float(
            0.5
            * np.sum(
                np.log(2.0 * np.pi * variance)
                + (y_array - mean) ** 2 / variance
            )
        )

    results = [
        minimize(
            objective,
            x0=np.array([coefficient, intercept, tau_start], dtype=float),
            method="L-BFGS-B",
            bounds=((0.0, None), (None, None), (0.0, None)),
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 2000},
        )
        for tau_start in tau_starts
    ]
    best = min(results, key=lambda result: float(result.fun))
    fitted_coefficient, fitted_intercept, fitted_tau = best.x
    slope = float(fitted_coefficient / scale)
    nll = gaussian_nll(
        y_array,
        model_array,
        sem_array,
        sim_se_array,
        slope,
        float(fitted_intercept),
        float(fitted_tau),
    )
    return ObservationFit(
        slope=slope,
        intercept=float(fitted_intercept),
        tau=float(fitted_tau),
        nll=nll,
        success=bool(best.success),
        message=str(best.message),
        n_points=int(y_array.size),
    )


def fit_intercept_null(y: ArrayLike, sem: ArrayLike) -> ObservationFit:
    """Fit an intercept-only null model with an additional variance term."""

    y_array = _as_vector("y", y)
    sem_array = _as_vector("sem", sem)
    if y_array.size != sem_array.size:
        raise ValueError("y and sem must have equal lengths")
    if y_array.size < 2:
        raise ValueError("at least two observations are required")
    if np.any(sem_array < 0.0):
        raise ValueError("sem must be non-negative")

    def objective(parameters: NDArray[np.float64]) -> float:
        intercept, tau = parameters
        variance = np.maximum(sem_array**2 + tau**2, _VARIANCE_FLOOR)
        return float(
            0.5
            * np.sum(
                np.log(2.0 * np.pi * variance)
                + (y_array - intercept) ** 2 / variance
            )
        )

    starts = (
        np.array([float(np.mean(y_array)), 0.0]),
        np.array([float(np.mean(y_array)), float(np.std(y_array))]),
    )
    results = [
        minimize(
            objective,
            x0=start,
            method="L-BFGS-B",
            bounds=((None, None), (0.0, None)),
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 2000},
        )
        for start in starts
    ]
    best = min(results, key=lambda result: float(result.fun))
    intercept, tau = best.x
    return ObservationFit(
        slope=0.0,
        intercept=float(intercept),
        tau=float(tau),
        nll=float(best.fun),
        success=bool(best.success),
        message=str(best.message),
        n_points=int(y_array.size),
    )


def predict_observation(
    model_mean: ArrayLike,
    sem: ArrayLike,
    sim_se: ArrayLike,
    fit: ObservationFit,
) -> ObservationPrediction:
    """Transform simulator output and propagate predictive uncertainty."""

    model_array = _as_vector("model_mean", model_mean)
    sem_array = _as_vector("sem", sem)
    sim_se_array = _as_vector("sim_se", sim_se)
    if len({model_array.size, sem_array.size, sim_se_array.size}) != 1:
        raise ValueError("model_mean, sem, and sim_se must have equal lengths")
    variance = observation_variance(sem_array, sim_se_array, fit.slope, fit.tau)
    mean = fit.intercept + fit.slope * model_array
    return ObservationPrediction(mean=mean, variance=variance)


def predictive_q2(y: ArrayLike, prediction: ArrayLike, null_prediction: ArrayLike) -> float:
    """Return held-out predictive Q2 relative to a training-only null model."""

    y_array = _as_vector("y", y)
    prediction_array = _as_vector("prediction", prediction)
    null_array = _as_vector("null_prediction", null_prediction)
    if len({y_array.size, prediction_array.size, null_array.size}) != 1:
        raise ValueError("y, prediction, and null_prediction must have equal lengths")
    numerator = float(np.sum((y_array - prediction_array) ** 2))
    denominator = float(np.sum((y_array - null_array) ** 2))
    if denominator <= _VARIANCE_FLOOR:
        raise ValueError("null prediction has zero held-out sum of squares")
    return float(1.0 - numerator / denominator)


def prediction_diagnostics(
    y: ArrayLike,
    mean: ArrayLike,
    variance: ArrayLike,
    *,
    interval_level: float = 0.95,
) -> PredictionDiagnostics:
    """Compute RMSE, standardized residuals, and interval coverage."""

    y_array = _as_vector("y", y)
    mean_array = _as_vector("mean", mean)
    variance_array = _as_vector("variance", variance)
    if len({y_array.size, mean_array.size, variance_array.size}) != 1:
        raise ValueError("y, mean, and variance must have equal lengths")
    if np.any(variance_array <= 0.0):
        raise ValueError("variance must be strictly positive")
    if not 0.0 < interval_level < 1.0:
        raise ValueError("interval_level must lie strictly between 0 and 1")

    residual = y_array - mean_array
    standard_error = np.sqrt(variance_array)
    critical_value = float(norm.ppf(0.5 + interval_level / 2.0))
    interval_lower = mean_array - critical_value * standard_error
    interval_upper = mean_array + critical_value * standard_error
    covered = (y_array >= interval_lower) & (y_array <= interval_upper)
    return PredictionDiagnostics(
        rmse=float(np.sqrt(np.mean(residual**2))),
        standardized_residuals=residual / standard_error,
        coverage=float(np.mean(covered)),
        interval_lower=interval_lower,
        interval_upper=interval_upper,
    )
