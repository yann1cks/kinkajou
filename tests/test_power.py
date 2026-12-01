"""Tests for simulation-based power planning."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from kinkajou import Cuped, Winsorization
from tests.factories import make_experiment, synthetic_power_frame


def test_plan_power_shape_and_reproducibility() -> None:
    exp = make_experiment(synthetic_power_frame())

    result = exp.plan_power(
        sample_sizes=[8, 12],
        target_effect=2.0,
        effect_mode="absolute",
        adjustment=Cuped(),
        baseline="centered",
        centering="multiplicative",
        n_simulations=8,
        n_resamples=40,
        seed=99,
    )
    again = exp.plan_power(
        sample_sizes=[8, 12],
        target_effect=2.0,
        effect_mode="absolute",
        adjustment=Cuped(),
        baseline="centered",
        centering="multiplicative",
        n_simulations=8,
        n_resamples=40,
        seed=99,
    )

    assert result.as_dicts() == again.as_dicts()
    assert result.to_polars().height == 2
    assert result.to_pandas().shape[0] == 2
    assert set(result.to_polars()["sample_size_per_group"].to_list()) == {8, 12}
    assert result.to_polars()["simulated_total_effect"].to_list() == pytest.approx([2.0, 2.0])
    assert result.to_polars()["effect_interpretation"].to_list() == ["total", "total"]
    assert result.to_polars()["estimated_power_standard_error"].is_not_null().all()


def test_power_target_is_calibrated_on_the_winsorized_estimand() -> None:
    outcomes = np.array([0.0] * 8 + [100.0, 100.0])
    frame = pl.DataFrame(
        {
            "customer_id": np.arange(20),
            "pre_value": np.zeros(20),
            "post_value": np.concatenate([outcomes, outcomes]),
            "variant": ["control"] * 10 + ["treatment"] * 10,
        }
    )
    experiment = make_experiment(frame)

    result = experiment.plan_power(
        sample_sizes=[10],
        target_effect=0.1,
        effect_mode="relative",
        adjustment=Winsorization(upper=0.1),
        n_simulations=2,
        n_resamples=40,
        seed=1,
    ).to_polars()

    assert result["simulated_total_effect"].item() == pytest.approx(0.1)
    assert result["calibrated_injected_effect"].item() == pytest.approx(1.0)


def test_power_detection_uses_both_sides_of_a_two_sided_interval() -> None:
    from kinkajou.experiment import _detected

    result = make_experiment().analyze(n_resamples=40, seed=2)
    negative_rejection = replace(result, absolute_ci_low=-2.0, absolute_ci_high=-1.0)

    assert _detected(negative_rejection, "absolute")


def test_private_regression_adjustment_reuses_power_pipeline() -> None:
    from kinkajou.adjustments import _RegressionAdjustment

    experiment = make_experiment(synthetic_power_frame())
    result = experiment.plan_power(
        sample_sizes=[8],
        target_effect=1.0,
        effect_mode="absolute",
        adjustment=_RegressionAdjustment(["pre_value"]),
        n_simulations=2,
        n_resamples=40,
        seed=3,
    ).to_polars()

    assert result["adjustments"].to_list() == [["regression_adjustment"]]
    assert result["simulated_total_effect"].item() == pytest.approx(1.0)
