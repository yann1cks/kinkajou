"""Tests for adjustment configuration and application."""

from __future__ import annotations

import numpy as np
import pytest

from kinkajou import Cuped, Winsorization
from kinkajou.adjustments import apply_adjustments, normalize_adjustments


def test_winsorization_object_and_adjustment_list_use_common_cutoffs() -> None:
    y_t = np.array([3.0, 100.0])
    y_c = np.array([1.0, 2.0])
    pre_t = np.array([1.0, 2.0])
    pre_c = np.array([1.0, 2.0])
    winsorization = Winsorization(lower=0.0, upper=0.25)
    result = apply_adjustments(y_t, y_c, pre_t, pre_c, normalize_adjustments([winsorization, Cuped()]))

    expected_upper = float(np.quantile(np.concatenate([y_t, y_c]), 0.75))
    assert result.winsorization_upper_value == pytest.approx(expected_upper)
    assert result.mean_treatment == pytest.approx(np.mean([3.0, expected_upper]))
    assert result.cuped_theta is not None

    with pytest.raises(ValueError, match="final adjustment"):
        normalize_adjustments([Cuped(), winsorization])
    with pytest.raises(ValueError, match="sum to less than 1"):
        Winsorization(lower=0.5, upper=0.5)
    assert Winsorization(0.01) == Winsorization(lower=0.01, upper=0.01)
