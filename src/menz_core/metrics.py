"""
metrics.py — Scalar metric utilities.

Only ``r2_score`` is needed; implemented here to avoid a scikit-learn
dependency.  The formula matches sklearn's implementation exactly.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

ArrayF = NDArray[np.float64]

_EPS: float = 1e-12


def compute_ec50(x: ArrayF, y_norm: ArrayF) -> float:
    """Estimate EC50 [same units as x] by linear interpolation on normalised curve.

    EC50 is the x-value where y_norm first reaches 0.5 (half-maximum).
    Returns float('nan') if the curve never reaches 0.5.

    Parameters
    ----------
    x:
        Stimulus intensity values (must be sorted ascending).
    y_norm:
        Normalised response values in [0, 1].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y_norm, dtype=float)
    for i in range(len(y) - 1):
        if y[i] <= 0.5 <= y[i + 1]:
            # Linear interpolation
            frac = (0.5 - y[i]) / max(y[i + 1] - y[i], _EPS)
            return float(x[i] + frac * (x[i + 1] - x[i]))
    return float("nan")


def compute_rolloff(y_norm: ArrayF) -> float:
    """Compute roll-off percentage from a normalised dose-response curve.

    roll-off [%] = (peak - last_point) / peak * 100

    Returns 0.0 if curve is monotonically increasing (no roll-off).
    Negative values (last > peak) are clipped to 0.

    Parameters
    ----------
    y_norm:
        Normalised response values (already divided by their max).
    """
    y = np.asarray(y_norm, dtype=float)
    peak = float(np.max(y))
    if peak < _EPS:
        return 0.0
    rolloff = (peak - float(y[-1])) / peak * 100.0
    return max(rolloff, 0.0)


def r2_score(y_true: ArrayF, y_pred: ArrayF) -> float:
    """Return coefficient of determination R².

    Parameters
    ----------
    y_true:
        Reference (observed) values.
    y_pred:
        Model-predicted values at the same x-coordinates.

    Returns
    -------
    float
        R² ∈ (-∞, 1].  Returns 0.0 when ``y_true`` has zero variance
        (degenerate case) to avoid division-by-zero.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < _EPS:
        return 0.0
    return 1.0 - ss_res / ss_tot
