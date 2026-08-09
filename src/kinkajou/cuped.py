"""CUPED covariate adjustment."""

from __future__ import annotations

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
    differ between treatment and control. For mean outcomes, the resulting
    augmentation is asymptotically equivalent to fully interacted ANCOVA2;
    it is not the pooled outcome-only residualization that omits treatment.
    Correct Frisch--Waugh--Lovell orthogonalization instead residualizes both
    outcome and treatment with respect to the covariate. See Deng et al.
    (2023), https://arxiv.org/abs/2312.02935, Lin (2013), DOI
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
    if not np.isfinite(y_t).all() or not np.isfinite(y_c).all():
        raise ValueError("CUPED requires finite post-period values for all analyzed units.")
    if not np.isfinite(pre_t).all() or not np.isfinite(pre_c).all():
        raise ValueError("CUPED requires finite pre-period values for all analyzed units.")

    pre_scale = float(max(np.max(np.abs(pre_t)), np.max(np.abs(pre_c))))
    if pre_scale == 0.0:
        return y_t.copy(), y_c.copy(), 0.0
    unit_pre_t = pre_t / pre_scale
    unit_pre_c = pre_c / pre_scale
    center = float((np.sum(unit_pre_t) + np.sum(unit_pre_c)) / (pre_t.size + pre_c.size))
    centered_t = unit_pre_t - center
    centered_c = unit_pre_c - center
    variation_scale = float(max(np.max(np.abs(centered_t)), np.max(np.abs(centered_c))))
    if variation_scale == 0.0:
        return y_t.copy(), y_c.copy(), 0.0

    outcome_scale = float(max(np.max(np.abs(y_t)), np.max(np.abs(y_c))))
    if outcome_scale == 0.0:
        return y_t.copy(), y_c.copy(), 0.0

    scaled_t = centered_t / variation_scale
    scaled_c = centered_c / variation_scale
    scaled_y_t = y_t / outcome_scale
    scaled_y_c = y_c / outcome_scale
    var_t = float(np.var(scaled_t, ddof=1)) if scaled_t.size > 1 else 0.0
    var_c = float(np.var(scaled_c, ddof=1)) if scaled_c.size > 1 else 0.0
    cov_t = float(np.cov(scaled_y_t, scaled_t, ddof=1)[0, 1]) if scaled_t.size > 1 else 0.0
    cov_c = float(np.cov(scaled_y_c, scaled_c, ddof=1)[0, 1]) if scaled_c.size > 1 else 0.0
    denominator = var_t / pre_t.size + var_c / pre_c.size
    if denominator == 0.0:
        scaled_theta = 0.0
    else:
        scaled_theta = (cov_t / pre_t.size + cov_c / pre_c.size) / denominator

    theta = scaled_theta * outcome_scale / (pre_scale * variation_scale)
    adjusted_t = (scaled_y_t - scaled_theta * scaled_t) * outcome_scale
    adjusted_c = (scaled_y_c - scaled_theta * scaled_c) * outcome_scale
    return adjusted_t, adjusted_c, float(theta)
