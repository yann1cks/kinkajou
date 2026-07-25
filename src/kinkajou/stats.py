"""Small NumPy statistics used by the inference engine."""

from __future__ import annotations

import math

import numpy as np


def validate_groups(y_treatment: np.ndarray, y_control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert and validate treatment and control outcome arrays.

    Args:
        y_treatment: Treatment-group outcomes.
        y_control: Control-group outcomes.

    Returns:
        One-dimensional finite floating-point arrays.

    Raises:
        ValueError: If either group is empty, multidimensional, or non-finite.
    """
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
    """Return the treatment-minus-control difference in means."""
    y_t, y_c = validate_groups(y_treatment, y_control)
    return float(np.mean(y_t) - np.mean(y_c))


def relative_lift(y_treatment: np.ndarray, y_control: np.ndarray) -> float:
    """Return the mean difference relative to the control mean.

    Raises:
        ValueError: If the control mean is not positive.
    """
    y_t, y_c = validate_groups(y_treatment, y_control)
    outcome_scale = float(max(np.max(np.abs(y_t)), np.max(np.abs(y_c))))
    if outcome_scale == 0.0:
        raise ValueError("Relative lift is undefined because the control mean is not positive.")
    mean_treatment = float(np.mean(y_t / outcome_scale))
    control_mean = float(np.mean(y_c / outcome_scale))
    if control_mean <= 0.0:
        raise ValueError("Relative lift is undefined because the control mean is not positive.")
    return float((mean_treatment - control_mean) / control_mean)


def studentized_mean_difference(y_treatment: np.ndarray, y_control: np.ndarray) -> float:
    """Return the unequal-variance studentized difference in means."""
    y_t, y_c = validate_groups(y_treatment, y_control)
    outcome_scale = float(max(np.max(np.abs(y_t)), np.max(np.abs(y_c))))
    if outcome_scale == 0.0:
        return 0.0
    scaled_t = y_t / outcome_scale
    scaled_c = y_c / outcome_scale
    var_t = float(np.var(scaled_t, ddof=1)) if scaled_t.size > 1 else 0.0
    var_c = float(np.var(scaled_c, ddof=1)) if scaled_c.size > 1 else 0.0
    denominator = math.sqrt(var_t / y_t.size + var_c / y_c.size)
    if denominator == 0.0:
        difference = float(np.mean(scaled_t) - np.mean(scaled_c))
        if difference == 0.0:
            return 0.0
        return math.copysign(math.inf, difference)
    return float((np.mean(scaled_t) - np.mean(scaled_c)) / denominator)


def group_summary(y_treatment: np.ndarray, y_control: np.ndarray) -> dict[str, float | int]:
    """Return sample sizes, means, and sample variances for both groups."""
    y_t, y_c = validate_groups(y_treatment, y_control)
    return {
        "n_treatment": int(y_t.size),
        "n_control": int(y_c.size),
        "mean_treatment": float(np.mean(y_t)),
        "mean_control": float(np.mean(y_c)),
        "variance_treatment": float(np.var(y_t, ddof=1)) if y_t.size > 1 else 0.0,
        "variance_control": float(np.var(y_c, ddof=1)) if y_c.size > 1 else 0.0,
    }
