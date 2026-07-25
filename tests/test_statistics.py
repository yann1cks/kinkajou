"""Tests for low-level statistics and CUPED numerics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kinkajou.adjustments import apply_adjustments
from kinkajou.cuped import cuped_adjust
from kinkajou.stats import mean_diff, relative_lift, studentized_mean_difference


def test_statistics_match_hand_calculations() -> None:
    treatment = np.array([4.0, 6.0, 8.0])
    control = np.array([1.0, 2.0, 3.0])

    assert mean_diff(treatment, control) == 4.0
    assert relative_lift(treatment, control) == 2.0
    expected_studentized = 4.0 / math.sqrt(np.var(treatment, ddof=1) / 3 + np.var(control, ddof=1) / 3)
    assert studentized_mean_difference(treatment, control) == pytest.approx(expected_studentized)
    assert math.isinf(studentized_mean_difference(np.array([2.0, 2.0]), np.array([1.0, 1.0])))


def test_relative_lift_rejects_zero_control_mean() -> None:
    with pytest.raises(ValueError, match="control mean is not positive"):
        relative_lift(np.array([1.0]), np.array([0.0]))


def test_cuped_uses_weighted_within_arm_theta_and_requires_pre_values() -> None:
    pre_t = np.array([1.0, 2.0, 4.0])
    pre_c = np.array([1.0, 3.0, 4.0, 7.0])
    post_t = np.array([2.0, 5.0, 9.0])
    post_c = np.array([1.0, 2.0, 4.0, 8.0])

    adjusted_t, adjusted_c, theta = cuped_adjust(post_t, post_c, pre_t, pre_c)
    expected_theta = (
        np.cov(post_t, pre_t, ddof=1)[0, 1] / post_t.size + np.cov(post_c, pre_c, ddof=1)[0, 1] / post_c.size
    ) / (np.var(pre_t, ddof=1) / pre_t.size + np.var(pre_c, ddof=1) / pre_c.size)

    assert theta == pytest.approx(expected_theta)
    expected_effect = np.mean(post_t) - np.mean(post_c) - theta * (np.mean(pre_t) - np.mean(pre_c))
    assert np.mean(adjusted_t) - np.mean(adjusted_c) == pytest.approx(expected_effect)
    with pytest.raises(ValueError, match="pre-period"):
        cuped_adjust(post_t, post_c, np.array([1.0, np.nan, 4.0]), pre_c)


def test_statistics_are_invariant_to_measurement_scale() -> None:
    pre_t = np.array([1.0, 2.0, 4.0])
    pre_c = np.array([1.0, 3.0, 4.0, 7.0])
    post_t = np.array([2.0, 5.0, 9.0])
    post_c = np.array([1.0, 2.0, 4.0, 8.0])

    adjusted_t, adjusted_c, theta = cuped_adjust(post_t, post_c, pre_t, pre_c)
    for covariate_scale in (1e-200, 1e-8, 1e200):
        scaled_t, scaled_c, scaled_theta = cuped_adjust(
            post_t,
            post_c,
            pre_t * covariate_scale,
            pre_c * covariate_scale,
        )
        assert scaled_t == pytest.approx(adjusted_t)
        assert scaled_c == pytest.approx(adjusted_c)
        assert scaled_theta * covariate_scale == pytest.approx(theta)
    for outcome_scale in (1e-200, 1e-14, 1e200):
        assert studentized_mean_difference(post_t * outcome_scale, post_c * outcome_scale) == pytest.approx(
            studentized_mean_difference(post_t, post_c)
        )
        assert relative_lift(post_t * outcome_scale, post_c * outcome_scale) == pytest.approx(
            relative_lift(post_t, post_c)
        )
    large_y_t, large_y_c, large_y_theta = cuped_adjust(post_t * 1e200, post_c * 1e200, pre_t, pre_c)
    assert large_y_t / 1e200 == pytest.approx(adjusted_t)
    assert large_y_c / 1e200 == pytest.approx(adjusted_c)
    assert large_y_theta / 1e200 == pytest.approx(theta)
    plain_result = apply_adjustments(post_t, post_c, pre_t, pre_c, ())
    scaled_result = apply_adjustments(post_t * 1e-14, post_c * 1e-14, pre_t, pre_c, ())
    assert scaled_result.relative_effect == pytest.approx(plain_result.relative_effect)
