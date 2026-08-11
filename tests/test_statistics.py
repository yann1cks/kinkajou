"""Tests for low-level statistics and CUPED numerics."""

from __future__ import annotations

import numpy as np
import pytest

from kinkajou.adjustments import apply_adjustments
from kinkajou.cuped import cuped_adjust
from kinkajou.regression import regression_adjust
from kinkajou.stats import mean_diff, relative_lift


def test_statistics_match_hand_calculations() -> None:
    treatment = np.array([4.0, 6.0, 8.0])
    control = np.array([1.0, 2.0, 3.0])

    assert mean_diff(treatment, control) == 4.0
    assert relative_lift(treatment, control) == 2.0


def test_relative_lift_rejects_zero_control_mean() -> None:
    with pytest.raises(ValueError, match="control mean is not positive"):
        relative_lift(np.array([1.0]), np.array([0.0]))


def test_cuped_uses_weighted_within_arm_theta_and_requires_pre_values() -> None:
    pre_t = np.array([1.0, 2.0, 4.0])
    pre_c = np.array([1.0, 3.0, 4.0, 7.0])
    post_t = np.array([2.0, 5.0, 9.0])
    post_c = np.array([1.0, 2.0, 4.0, 8.0])

    adjusted_t, adjusted_c, coefficients = cuped_adjust(post_t, post_c, pre_t, pre_c)
    theta = coefficients.item()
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

    adjusted_t, adjusted_c, coefficients = cuped_adjust(post_t, post_c, pre_t, pre_c)
    theta = coefficients.item()
    for covariate_scale in (1e-200, 1e-8, 1e200):
        scaled_t, scaled_c, scaled_coefficients = cuped_adjust(
            post_t,
            post_c,
            pre_t * covariate_scale,
            pre_c * covariate_scale,
        )
        assert scaled_t == pytest.approx(adjusted_t)
        assert scaled_c == pytest.approx(adjusted_c)
        assert scaled_coefficients.item() * covariate_scale == pytest.approx(theta)
    for outcome_scale in (1e-200, 1e-14, 1e200):
        assert relative_lift(post_t * outcome_scale, post_c * outcome_scale) == pytest.approx(
            relative_lift(post_t, post_c)
        )
    large_y_t, large_y_c, large_y_coefficients = cuped_adjust(post_t * 1e200, post_c * 1e200, pre_t, pre_c)
    assert large_y_t / 1e200 == pytest.approx(adjusted_t)
    assert large_y_c / 1e200 == pytest.approx(adjusted_c)
    assert large_y_coefficients.item() / 1e200 == pytest.approx(theta)
    plain_result = apply_adjustments(post_t, post_c, pre_t[:, None], pre_c[:, None], ("pre",), ())
    scaled_result = apply_adjustments(
        post_t * 1e-14,
        post_c * 1e-14,
        pre_t[:, None],
        pre_c[:, None],
        ("pre",),
        (),
    )
    assert scaled_result.relative_effect == pytest.approx(plain_result.relative_effect)


def test_multivariate_cuped_matches_weighted_covariance_solution() -> None:
    x_t = np.array([[1.0, 4.0], [2.0, 1.0], [4.0, 3.0], [7.0, 8.0]])
    x_c = np.array([[0.0, 2.0], [2.0, 5.0], [3.0, 1.0], [5.0, 7.0], [8.0, 4.0]])
    y_t = np.array([4.0, 3.0, 8.0, 15.0])
    y_c = np.array([1.0, 5.0, 4.0, 11.0, 13.0])

    adjusted_t, adjusted_c, coefficients = cuped_adjust(y_t, y_c, x_t, x_c)
    covariance_x = np.cov(x_t, rowvar=False, ddof=1) / y_t.size + np.cov(x_c, rowvar=False, ddof=1) / y_c.size
    covariance_xy = (x_t - np.mean(x_t, axis=0)).T @ (y_t - np.mean(y_t)) / (y_t.size - 1) / y_t.size + (
        x_c - np.mean(x_c, axis=0)
    ).T @ (y_c - np.mean(y_c)) / (y_c.size - 1) / y_c.size
    expected = np.linalg.lstsq(covariance_x, covariance_xy, rcond=None)[0]

    assert coefficients == pytest.approx(expected)
    expected_effect = np.mean(y_t) - np.mean(y_c) - expected @ (np.mean(x_t, axis=0) - np.mean(x_c, axis=0))
    assert np.mean(adjusted_t) - np.mean(adjusted_c) == pytest.approx(expected_effect)

    scales = np.array([1e-8, 1e8])
    scaled_t, scaled_c, scaled_coefficients = cuped_adjust(y_t, y_c, x_t * scales, x_c * scales)
    assert scaled_t == pytest.approx(adjusted_t)
    assert scaled_c == pytest.approx(adjusted_c)
    assert scaled_coefficients * scales == pytest.approx(coefficients)


def test_multivariate_cuped_handles_constant_and_collinear_covariates() -> None:
    x_t = np.array([[1.0, 2.0, 5.0], [2.0, 4.0, 5.0], [3.0, 6.0, 5.0]])
    x_c = np.array([[0.0, 0.0, 5.0], [1.0, 2.0, 5.0], [4.0, 8.0, 5.0]])
    y_t = np.array([4.0, 7.0, 10.0])
    y_c = np.array([0.0, 3.0, 12.0])

    adjusted_t, adjusted_c, coefficients = cuped_adjust(y_t, y_c, x_t, x_c)

    assert np.isfinite(coefficients).all()
    assert coefficients[2] == 0.0
    assert np.isfinite(adjusted_t).all()
    assert np.isfinite(adjusted_c).all()


def test_ancova2_adjustment_matches_full_ols_and_fwl() -> None:
    x_c = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 0.0], [4.0, 2.0], [6.0, 5.0]])
    x_t = np.array([[1.0, 0.0], [2.0, 2.0], [3.0, 5.0], [5.0, 1.0], [7.0, 4.0], [8.0, 7.0]])
    y_c = 5.0 + x_c @ np.array([1.5, -0.5]) + np.array([0.1, -0.2, 0.2, -0.1, 0.0])
    y_t = 7.0 + x_t @ np.array([0.5, 1.0]) + np.array([-0.1, 0.2, -0.2, 0.1, 0.0, 0.1])

    adjusted_t, adjusted_c, slopes_t, slopes_c = regression_adjust(y_t, y_c, x_t, x_c)
    x = np.vstack((x_c, x_t))
    y = np.concatenate((y_c, y_t))
    treatment = np.concatenate((np.zeros(y_c.size), np.ones(y_t.size)))
    centered_x = x - np.mean(x, axis=0)
    full_design = np.column_stack((np.ones(y.size), treatment, centered_x, treatment[:, None] * centered_x))
    full_coefficients = np.linalg.lstsq(full_design, y, rcond=None)[0]

    nuisance = np.column_stack((np.ones(y.size), centered_x, treatment[:, None] * centered_x))
    residual_y = y - nuisance @ np.linalg.lstsq(nuisance, y, rcond=None)[0]
    residual_treatment = treatment - nuisance @ np.linalg.lstsq(nuisance, treatment, rcond=None)[0]
    fwl_effect = residual_treatment @ residual_y / (residual_treatment @ residual_treatment)

    adjusted_effect = np.mean(adjusted_t) - np.mean(adjusted_c)
    assert adjusted_effect == pytest.approx(full_coefficients[1])
    assert adjusted_effect == pytest.approx(fwl_effect)
    assert slopes_c == pytest.approx(full_coefficients[2:4])
    assert slopes_t == pytest.approx(full_coefficients[2:4] + full_coefficients[4:6])


def test_cuped_and_ancova2_are_distinct_but_agree_for_common_exact_slopes() -> None:
    x_c = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 0.0], [3.0, 3.0]])
    x_t = np.array([[1.0, 0.0], [2.0, 3.0], [3.0, 1.0], [4.0, 2.0]])
    common_slope = np.array([2.0, -1.0])
    y_c = 4.0 + x_c @ common_slope
    y_t = 6.0 + x_t @ common_slope

    cuped_t, cuped_c, _ = cuped_adjust(y_t, y_c, x_t, x_c)
    regression_t, regression_c, _, _ = regression_adjust(y_t, y_c, x_t, x_c)
    assert np.mean(cuped_t) - np.mean(cuped_c) == pytest.approx(2.0)
    assert np.mean(regression_t) - np.mean(regression_c) == pytest.approx(2.0)

    unequal_x_t = np.vstack((x_t, [[8.0, 6.0], [10.0, 4.0]]))
    unequal_y_t = 6.0 + unequal_x_t @ np.array([4.0, 0.5])
    cuped_t, cuped_c, _ = cuped_adjust(unequal_y_t, y_c, unequal_x_t, x_c)
    regression_t, regression_c, _, _ = regression_adjust(unequal_y_t, y_c, unequal_x_t, x_c)
    assert np.mean(cuped_t) - np.mean(cuped_c) != pytest.approx(np.mean(regression_t) - np.mean(regression_c))
