"""Bootstrap inference engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kinkajou.adjustments import (
    Adjustment,
    AdjustmentResult,
    FittedWinsorization,
    apply_adjustments,
    apply_fitted_winsorization,
    fit_winsorization,
    resampled_adjustments,
)
from kinkajou.stats import validate_groups


@dataclass(frozen=True)
class BootstrapResult:
    """Confidence intervals and relative-effect diagnostics from a bootstrap."""

    absolute_ci_low: float
    absolute_ci_high: float
    relative_ci_low: float | None
    relative_ci_high: float | None
    relative_effect_status: str
    invalid_relative_resamples: int
    invalid_relative_resample_fraction: float


def bootstrap_effects(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    covariates_treatment: np.ndarray,
    covariates_control: np.ndarray,
    covariate_names: tuple[str, ...],
    *,
    adjustments: tuple[Adjustment, ...],
    n_resamples: int,
    alpha: float,
    seed: int | None,
    fitted_winsorization: FittedWinsorization | None = None,
) -> BootstrapResult:
    """Bootstrap arms independently and refit only sample-fitted adjustments."""
    rng = np.random.default_rng(seed)
    y_t, y_c = validate_groups(y_treatment, y_control)
    x_t = np.asarray(covariates_treatment, dtype=float)
    x_c = np.asarray(covariates_control, dtype=float)
    fitted = fitted_winsorization or fit_winsorization(y_t, y_c, adjustments)
    if fitted is not None:
        y_t, y_c = apply_fitted_winsorization(y_t, y_c, fitted)
    sample_adjustments = resampled_adjustments(adjustments)
    absolute_estimates = np.empty(n_resamples, dtype=float)
    relative_estimates = np.empty(n_resamples, dtype=float)
    control_means = np.empty(n_resamples, dtype=float)

    for index in range(n_resamples):
        t_idx = rng.integers(0, y_t.size, size=y_t.size)
        c_idx = rng.integers(0, y_c.size, size=y_c.size)
        estimate = apply_adjustments(
            y_t[t_idx],
            y_c[c_idx],
            x_t[t_idx],
            x_c[c_idx],
            covariate_names,
            sample_adjustments,
        )
        absolute_estimates[index] = estimate.absolute_effect
        control_means[index] = estimate.mean_control
        relative_estimates[index] = estimate.relative_effect if estimate.relative_effect is not None else np.nan

    absolute_low, absolute_high = np.quantile(absolute_estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    invalid_relative = int(np.isnan(relative_estimates).sum())
    invalid_relative_fraction = invalid_relative / n_resamples
    control_low = float(np.quantile(control_means, alpha / 2.0))
    valid_relative = relative_estimates[~np.isnan(relative_estimates)]
    if control_low <= 0.0 or valid_relative.size == 0:
        relative_low = None
        relative_high = None
        relative_status = "unstable_control_mean"
    else:
        relative_low_value, relative_high_value = np.quantile(
            valid_relative,
            [alpha / 2.0, 1.0 - alpha / 2.0],
        )
        if np.isfinite(relative_low_value) and np.isfinite(relative_high_value):
            relative_low = float(relative_low_value)
            relative_high = float(relative_high_value)
            relative_status = "ok"
        else:
            relative_low = None
            relative_high = None
            relative_status = "unstable_control_mean"

    return BootstrapResult(
        absolute_ci_low=float(absolute_low),
        absolute_ci_high=float(absolute_high),
        relative_ci_low=relative_low,
        relative_ci_high=relative_high,
        relative_effect_status=relative_status,
        invalid_relative_resamples=invalid_relative,
        invalid_relative_resample_fraction=invalid_relative_fraction,
    )


def relative_status(estimate: AdjustmentResult) -> str:
    """Return the point-estimate status for relative lift."""
    return "ok" if estimate.relative_effect is not None else "undefined_control_mean"
