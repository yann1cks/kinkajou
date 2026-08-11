"""CUPED covariate adjustment."""

from __future__ import annotations

import numpy as np


def cuped_adjust(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    covariates_treatment: np.ndarray,
    covariates_control: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return CUPED-adjusted outcomes using a weighted within-arm coefficient.

    The common coefficient vector minimizes the variance of the adjusted
    difference in means. A scaled least-squares system provides the
    minimum-norm solution when covariates are constant or collinear.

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
    x_t = _covariate_matrix(covariates_treatment, y_t.size)
    x_c = _covariate_matrix(covariates_control, y_c.size)
    if x_t.shape[1] != x_c.shape[1]:
        raise ValueError("Treatment and control must have the same CUPED covariates.")
    if x_t.shape[1] == 0:
        raise ValueError("CUPED adjustment requires at least one covariate.")
    if y_t.size == 0 or y_c.size == 0:
        raise ValueError("CUPED adjustment requires non-empty treatment and control groups.")
    if not np.isfinite(y_t).all() or not np.isfinite(y_c).all():
        raise ValueError("CUPED requires finite post-period values for all analyzed units.")
    if not np.isfinite(x_t).all() or not np.isfinite(x_c).all():
        raise ValueError("CUPED requires finite pre-period values for all analyzed units.")

    pooled_center = (np.sum(x_t, axis=0) + np.sum(x_c, axis=0)) / (x_t.shape[0] + x_c.shape[0])
    centered_t = x_t - pooled_center
    centered_c = x_c - pooled_center
    covariate_scale = np.maximum(np.max(np.abs(centered_t), axis=0), np.max(np.abs(centered_c), axis=0))
    varying = covariate_scale > 0.0
    coefficients = np.zeros(x_t.shape[1], dtype=float)
    if not np.any(varying):
        return y_t.copy(), y_c.copy(), coefficients

    outcome_scale = float(max(np.max(np.abs(y_t)), np.max(np.abs(y_c))))
    if outcome_scale == 0.0:
        return y_t.copy(), y_c.copy(), coefficients

    scaled_t = centered_t[:, varying] / covariate_scale[varying]
    scaled_c = centered_c[:, varying] / covariate_scale[varying]
    scaled_y_t = y_t / outcome_scale
    scaled_y_c = y_c / outcome_scale
    design_blocks: list[np.ndarray] = []
    outcome_blocks: list[np.ndarray] = []
    for x_group, y_group in ((scaled_t, scaled_y_t), (scaled_c, scaled_y_c)):
        if y_group.size > 1:
            weight = np.sqrt(y_group.size * (y_group.size - 1))
            design_blocks.append((x_group - np.mean(x_group, axis=0)) / weight)
            outcome_blocks.append((y_group - np.mean(y_group)) / weight)
    if design_blocks:
        scaled_coefficients = np.linalg.lstsq(
            np.vstack(design_blocks),
            np.concatenate(outcome_blocks),
            rcond=None,
        )[0]
    else:
        scaled_coefficients = np.zeros(np.count_nonzero(varying), dtype=float)

    coefficients[varying] = scaled_coefficients * outcome_scale / covariate_scale[varying]
    adjusted_t = y_t - centered_t @ coefficients
    adjusted_c = y_c - centered_c @ coefficients
    return adjusted_t, adjusted_c, coefficients


def _covariate_matrix(values: np.ndarray, expected_rows: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, np.newaxis]
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows:
        raise ValueError("Each outcome array must align with its covariate matrix.")
    return matrix
