"""Small NumPy statistics used by the inference engine."""

from __future__ import annotations

import math

import numpy as np


def validate_groups(y_treatment: np.ndarray, y_control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_t = np.asarray(y_treatment, dtype=float)
    y_c = np.asarray(y_control, dtype=float)
    if y_t.ndim != 1 or y_c.ndim != 1:
        raise ValueError("Outcome arrays must be one-dimensional.")
    if y_t.size == 0:
        raise ValueError("Treatment group is empty.")
    if y_c.size == 0:
        raise ValueError("Control group is empty.")
    if not np.isfinite(y_t).all() or not np.isfinite(y_c).all():
        raise ValueError("Outcome arrays must contain only finite values.")
    return y_t, y_c


def mean_diff(y_treatment: np.ndarray, y_control: np.ndarray) -> float:
    y_t, y_c = validate_groups(y_treatment, y_control)
    return float(np.mean(y_t) - np.mean(y_c))


def relative_lift(y_treatment: np.ndarray, y_control: np.ndarray) -> float:
    y_t, y_c = validate_groups(y_treatment, y_control)
    control_mean = float(np.mean(y_c))
    if math.isclose(control_mean, 0.0, abs_tol=1e-12):
        raise ValueError("Relative lift is undefined because the control mean is zero.")
    return float((np.mean(y_t) - control_mean) / control_mean)


def studentized_mean_difference(y_treatment: np.ndarray, y_control: np.ndarray) -> float:
    """Return the unequal-variance studentized difference in means."""
    y_t, y_c = validate_groups(y_treatment, y_control)
    var_t = float(np.var(y_t, ddof=1)) if y_t.size > 1 else 0.0
    var_c = float(np.var(y_c, ddof=1)) if y_c.size > 1 else 0.0
    denominator = math.sqrt(var_t / y_t.size + var_c / y_c.size)
    if math.isclose(denominator, 0.0, abs_tol=1e-12):
        difference = float(np.mean(y_t) - np.mean(y_c))
        if math.isclose(difference, 0.0, abs_tol=1e-12):
            return 0.0
        return math.copysign(math.inf, difference)
    return float((np.mean(y_t) - np.mean(y_c)) / denominator)


def group_summary(y_treatment: np.ndarray, y_control: np.ndarray) -> dict[str, float | int]:
    y_t, y_c = validate_groups(y_treatment, y_control)
    return {
        "n_treatment": int(y_t.size),
        "n_control": int(y_c.size),
        "mean_treatment": float(np.mean(y_t)),
        "mean_control": float(np.mean(y_c)),
        "variance_treatment": float(np.var(y_t, ddof=1)) if y_t.size > 1 else 0.0,
        "variance_control": float(np.var(y_c, ddof=1)) if y_c.size > 1 else 0.0,
    }
