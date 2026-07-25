"""Bootstrap and permutation inference engines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kinkajou.adjustments import Adjustment, AdjustmentResult, apply_adjustments
from kinkajou.stats import studentized_mean_difference, validate_groups


@dataclass(frozen=True)
class BootstrapResult:
    absolute_ci_low: float
    absolute_ci_high: float
    relative_ci_low: float | None
    relative_ci_high: float | None
    relative_effect_status: str
    invalid_relative_resamples: int


@dataclass(frozen=True)
class PermutationResult:
    p_value: float
    observed_statistic: float


def bootstrap_effects(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    pre_treatment: np.ndarray,
    pre_control: np.ndarray,
    *,
    adjustments: tuple[Adjustment, ...],
    n_resamples: int,
    alpha: float,
    seed: int | None,
) -> BootstrapResult:
    """Bootstrap treatment and control independently and refit adjustments."""
    rng = np.random.default_rng(seed)
    y_t, y_c = validate_groups(y_treatment, y_control)
    pre_t = np.asarray(pre_treatment, dtype=float)
    pre_c = np.asarray(pre_control, dtype=float)
    absolute_estimates = np.empty(n_resamples, dtype=float)
    relative_estimates = np.empty(n_resamples, dtype=float)
    control_means = np.empty(n_resamples, dtype=float)

    for index in range(n_resamples):
        t_idx = rng.integers(0, y_t.size, size=y_t.size)
        c_idx = rng.integers(0, y_c.size, size=y_c.size)
        estimate = apply_adjustments(
            y_t[t_idx],
            y_c[c_idx],
            pre_t[t_idx],
            pre_c[c_idx],
            adjustments,
        )
        absolute_estimates[index] = estimate.absolute_effect
        control_means[index] = estimate.mean_control
        relative_estimates[index] = estimate.relative_effect if estimate.relative_effect is not None else np.nan

    absolute_low, absolute_high = np.quantile(absolute_estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    invalid_relative = int(np.isnan(relative_estimates).sum())
    control_low, control_high = np.quantile(control_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    if invalid_relative or control_low <= 0.0 <= control_high:
        relative_low = None
        relative_high = None
        relative_status = "unstable_control_mean"
    else:
        relative_low_value, relative_high_value = np.quantile(
            relative_estimates,
            [alpha / 2.0, 1.0 - alpha / 2.0],
        )
        relative_low = float(relative_low_value)
        relative_high = float(relative_high_value)
        relative_status = "ok"

    return BootstrapResult(
        absolute_ci_low=float(absolute_low),
        absolute_ci_high=float(absolute_high),
        relative_ci_low=relative_low,
        relative_ci_high=relative_high,
        relative_effect_status=relative_status,
        invalid_relative_resamples=invalid_relative,
    )


def permutation_p_value(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    pre_treatment: np.ndarray,
    pre_control: np.ndarray,
    *,
    adjustments: tuple[Adjustment, ...],
    alternative: str,
    n_resamples: int,
    seed: int | None,
) -> PermutationResult:
    """Permute complete unit records and refit adjustments in every sample."""
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("Invalid alternative. Expected 'two-sided', 'greater', or 'less'.")
    rng = np.random.default_rng(seed)
    y_t, y_c = validate_groups(y_treatment, y_control)
    pre_t = np.asarray(pre_treatment, dtype=float)
    pre_c = np.asarray(pre_control, dtype=float)
    observed_estimate = apply_adjustments(y_t, y_c, pre_t, pre_c, adjustments)
    observed = studentized_mean_difference(observed_estimate.treatment, observed_estimate.control)
    pooled_y = np.concatenate([y_t, y_c])
    pooled_pre = np.concatenate([pre_t, pre_c])
    n_treatment = y_t.size
    extreme_count = 0

    for _ in range(n_resamples):
        indices = rng.permutation(pooled_y.size)
        treatment_indices = indices[:n_treatment]
        control_indices = indices[n_treatment:]
        estimate = apply_adjustments(
            pooled_y[treatment_indices],
            pooled_y[control_indices],
            pooled_pre[treatment_indices],
            pooled_pre[control_indices],
            adjustments,
        )
        permuted = studentized_mean_difference(estimate.treatment, estimate.control)
        if alternative == "two-sided" and abs(permuted) >= abs(observed):
            extreme_count += 1
        elif alternative == "greater" and permuted >= observed:
            extreme_count += 1
        elif alternative == "less" and permuted <= observed:
            extreme_count += 1

    return PermutationResult(
        p_value=float((extreme_count + 1) / (n_resamples + 1)),
        observed_statistic=observed,
    )


def relative_status(estimate: AdjustmentResult) -> str:
    """Return the point-estimate status for relative lift."""
    return "ok" if estimate.relative_effect is not None else "undefined_control_mean"
