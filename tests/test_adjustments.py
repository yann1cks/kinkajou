"""Tests for adjustment configuration and application."""

from __future__ import annotations

import numpy as np
import pytest

from kinkajou import Cuped, Winsorization
from kinkajou.adjustments import _RegressionAdjustment, apply_adjustments, normalize_adjustments


def test_winsorization_object_and_adjustment_list_use_common_cutoffs() -> None:
    y_t = np.array([3.0, 100.0])
    y_c = np.array([1.0, 2.0])
    pre_t = np.array([1.0, 2.0])
    pre_c = np.array([1.0, 2.0])
    winsorization = Winsorization(lower=0.0, upper=0.25)
    result = apply_adjustments(
        y_t,
        y_c,
        pre_t[:, None],
        pre_c[:, None],
        ("pre_value",),
        normalize_adjustments([winsorization, Cuped()]),
    )

    expected_upper = float(np.quantile(np.concatenate([y_t, y_c]), 0.75))
    assert result.winsorization_upper_value == pytest.approx(expected_upper)
    assert result.mean_treatment == pytest.approx(np.mean([3.0, expected_upper]))
    assert result.adjustment_coefficients[0].adjustment == "cuped"

    with pytest.raises(ValueError, match="final adjustment"):
        normalize_adjustments([Cuped(), winsorization])
    with pytest.raises(ValueError, match="sum to less than 1"):
        Winsorization(lower=0.5, upper=0.5)
    assert Winsorization(0.01) == Winsorization(lower=0.01, upper=0.01)


def test_covariate_adjustment_configuration_and_selection_are_explicit() -> None:
    y_t = np.array([2.0, 4.0])
    y_c = np.array([1.0, 3.0])
    x_t = np.array([[1.0, 10.0], [2.0, 20.0]])
    x_c = np.array([[1.0, 12.0], [2.0, 18.0]])

    with pytest.raises(ValueError, match="multiple available"):
        apply_adjustments(y_t, y_c, x_t, x_c, ("pre_a", "pre_b"), (Cuped(),))
    with pytest.raises(ValueError, match="Unknown cuped"):
        apply_adjustments(y_t, y_c, x_t, x_c, ("pre_a", "pre_b"), (Cuped(["missing"]),))
    with pytest.raises(ValueError, match="At most one"):
        normalize_adjustments([Cuped(["pre_a"]), _RegressionAdjustment(["pre_a"])])
    with pytest.raises(ValueError, match="at least one"):
        Cuped([])
    with pytest.raises(TypeError, match="sequence"):
        Cuped("pre_a")  # type: ignore[arg-type]

    result = apply_adjustments(
        y_t,
        y_c,
        x_t,
        x_c,
        ("pre_a", "pre_b"),
        (Cuped(["pre_b"]),),
    )
    assert [coefficient.covariate for coefficient in result.adjustment_coefficients] == ["pre_b"]
