"""CUPED covariate adjustment."""

from __future__ import annotations

import math

import numpy as np


def cuped_adjust(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    pre_treatment: np.ndarray,
    pre_control: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return CUPED-adjusted outcomes using a weighted within-arm coefficient.

    The common coefficient minimizes the variance of the adjusted difference
    in means:

    ``theta = (cov_t / n_t + cov_c / n_c) / (var_t / n_t + var_c / n_c)``.

    Estimating within-arm moments avoids the loss of precision that a naive
    pooled coefficient can cause when allocation sizes or serial covariances
    differ between treatment and control. See Lin (2013), DOI
    ``10.1214/12-AOAS583``, and Nubank's implementation discussion:
    https://building.nubank.com/3-lessons-from-implementing-controlled-experiment-using-pre-experiment-data-cuped-at-nubank/

    The original CUPED method is described by Deng et al. (2013):
    https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf
    """
    y_t = np.asarray(y_treatment, dtype=float)
    y_c = np.asarray(y_control, dtype=float)
    pre_t = np.asarray(pre_treatment, dtype=float)
    pre_c = np.asarray(pre_control, dtype=float)
    if y_t.shape != pre_t.shape or y_c.shape != pre_c.shape:
        raise ValueError("Each post array must match its corresponding pre array for CUPED adjustment.")
    if y_t.size == 0 or y_c.size == 0:
        raise ValueError("CUPED adjustment requires non-empty treatment and control groups.")
    if not np.isfinite(pre_t).all() or not np.isfinite(pre_c).all():
        raise ValueError("CUPED requires finite pre-period values for all analyzed units.")

    var_t = float(np.var(pre_t, ddof=1)) if pre_t.size > 1 else 0.0
    var_c = float(np.var(pre_c, ddof=1)) if pre_c.size > 1 else 0.0
    cov_t = float(np.cov(y_t, pre_t, ddof=1)[0, 1]) if pre_t.size > 1 else 0.0
    cov_c = float(np.cov(y_c, pre_c, ddof=1)[0, 1]) if pre_c.size > 1 else 0.0
    denominator = var_t / pre_t.size + var_c / pre_c.size
    if math.isclose(denominator, 0.0, abs_tol=1e-12):
        theta = 0.0
    else:
        theta = (cov_t / pre_t.size + cov_c / pre_c.size) / denominator

    center = float(np.mean(np.concatenate([pre_t, pre_c])))
    return y_t - theta * (pre_t - center), y_c - theta * (pre_c - center), float(theta)
