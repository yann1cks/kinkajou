"""Private regression-adjustment implementation."""

from __future__ import annotations

import numpy as np

from kinkajou.cuped import _covariate_matrix


def regression_adjust(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    covariates_treatment: np.ndarray,
    covariates_control: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return fully interacted ANCOVA2-adjusted outcomes and arm slopes.

    Covariates are centered at their pooled means. Fitting separate slopes in
    each arm is algebraically equivalent to the treatment-interacted ANCOVA2
    model; its treatment contrast also equals correct Frisch--Waugh--Lovell
    residualization of both outcome and treatment assignment.
    """
    y_t = np.asarray(y_treatment, dtype=float)
    y_c = np.asarray(y_control, dtype=float)
    x_t = _covariate_matrix(covariates_treatment, y_t.size)
    x_c = _covariate_matrix(covariates_control, y_c.size)
    if x_t.shape[1] != x_c.shape[1]:
        raise ValueError("Treatment and control must have the same regression covariates.")
    if x_t.shape[1] == 0:
        raise ValueError("Regression adjustment requires at least one covariate.")
    if y_t.size == 0 or y_c.size == 0:
        raise ValueError("Regression adjustment requires non-empty treatment and control groups.")
    if not np.isfinite(y_t).all() or not np.isfinite(y_c).all():
        raise ValueError("Regression adjustment requires finite outcomes for all analyzed units.")
    if not np.isfinite(x_t).all() or not np.isfinite(x_c).all():
        raise ValueError("Regression adjustment requires finite covariates for all analyzed units.")

    pooled_center = (np.sum(x_t, axis=0) + np.sum(x_c, axis=0)) / (x_t.shape[0] + x_c.shape[0])
    centered_t = x_t - pooled_center
    centered_c = x_c - pooled_center
    covariate_scale = np.maximum(np.max(np.abs(centered_t), axis=0), np.max(np.abs(centered_c), axis=0))
    varying = covariate_scale > 0.0
    slopes_t = np.zeros(x_t.shape[1], dtype=float)
    slopes_c = np.zeros(x_c.shape[1], dtype=float)
    if not np.any(varying):
        return y_t.copy(), y_c.copy(), slopes_t, slopes_c

    outcome_scale = float(max(np.max(np.abs(y_t)), np.max(np.abs(y_c))))
    if outcome_scale == 0.0:
        return y_t.copy(), y_c.copy(), slopes_t, slopes_c

    scaled_t = centered_t[:, varying] / covariate_scale[varying]
    scaled_c = centered_c[:, varying] / covariate_scale[varying]
    scaled_slopes_t = _arm_slopes(y_t / outcome_scale, scaled_t)
    scaled_slopes_c = _arm_slopes(y_c / outcome_scale, scaled_c)
    slopes_t[varying] = scaled_slopes_t * outcome_scale / covariate_scale[varying]
    slopes_c[varying] = scaled_slopes_c * outcome_scale / covariate_scale[varying]
    adjusted_t = y_t - centered_t @ slopes_t
    adjusted_c = y_c - centered_c @ slopes_c
    return adjusted_t, adjusted_c, slopes_t, slopes_c


def _arm_slopes(outcome: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(outcome.size), covariates))
    return np.linalg.lstsq(design, outcome, rcond=None)[0][1:]
