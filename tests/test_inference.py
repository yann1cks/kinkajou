"""Tests for bootstrap inference and analysis results."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from kinkajou import Cuped, Winsorization
from kinkajou.adjustments import Adjustment, FittedWinsorization
from tests.factories import make_experiment, unit_frame


def test_bootstrap_cuped_analysis_is_invariant_to_covariate_scale() -> None:
    original = make_experiment().analyze(adjustment=Cuped(), n_resamples=100, seed=7)
    scaled_frame = unit_frame().with_columns((pl.col("pre_value") * 1e-8).alias("pre_value"))
    scaled = make_experiment(scaled_frame).analyze(adjustment=Cuped(), n_resamples=100, seed=7)

    assert scaled.absolute_effect == pytest.approx(original.absolute_effect)
    assert scaled.absolute_ci_low == pytest.approx(original.absolute_ci_low)
    assert scaled.absolute_ci_high == pytest.approx(original.absolute_ci_high)
    scaled_theta = scaled.adjustment_coefficients[0].value
    original_theta = original.adjustment_coefficients[0].value
    assert scaled_theta * 1e-8 == pytest.approx(original_theta)


def test_analyze_bootstrap_and_result_conversions_are_reproducible() -> None:
    exp = make_experiment()
    adjustments = [Winsorization(upper=0.01), Cuped()]

    first = exp.analyze(adjustment=adjustments, n_resamples=100, seed=10)
    second = exp.analyze(adjustment=adjustments, n_resamples=100, seed=10)

    assert first.as_dict() == second.as_dict()
    assert first.absolute_ci_low is not None
    assert first.absolute_ci_high is not None
    assert first.relative_ci_low is not None
    assert first.relative_ci_high is not None
    assert first.relative_effect == pytest.approx(first.absolute_effect / first.mean_control)
    assert first.adjustment_coefficients[0].adjustment == "cuped"
    assert first.adjustments == ("winsorization", "cuped")
    assert first.winsorization_lower_fraction == 0.0
    assert first.winsorization_upper_fraction == 0.01
    assert first.interval_method == "percentile"
    assert first.resampling_scheme == "within_arm"
    assert "unadjusted_absolute_effect" not in first.as_dict()
    assert "unadjusted_relative_effect" not in first.as_dict()
    assert first.to_polars().height == 1
    assert first.to_pandas().shape[0] == 1


def test_bootstrap_refits_cuped_in_every_resample(monkeypatch: pytest.MonkeyPatch) -> None:
    import kinkajou.adjustments as adjustment_module

    original = adjustment_module.cuped_adjust
    call_count = 0

    def counting_cuped(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal call_count
        call_count += 1
        return original(*args)

    monkeypatch.setattr(adjustment_module, "cuped_adjust", counting_cuped)
    make_experiment().analyze(adjustment=Cuped(), n_resamples=40, seed=8)

    assert call_count == 41


def test_bootstrap_refits_private_regression_adjustment_in_every_resample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kinkajou.adjustments as adjustment_module
    from kinkajou.adjustments import _RegressionAdjustment

    original = adjustment_module.regression_adjust
    call_count = 0

    def counting_regression(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal call_count
        call_count += 1
        return original(*args)

    monkeypatch.setattr(adjustment_module, "regression_adjust", counting_regression)
    make_experiment().analyze(
        adjustment=_RegressionAdjustment(["pre_value"]),
        n_resamples=40,
        seed=8,
    )

    assert call_count == 41


def test_winsorization_is_fitted_once_before_resampling(monkeypatch: pytest.MonkeyPatch) -> None:
    import kinkajou.experiment as experiment_module

    original = experiment_module.fit_winsorization
    call_count = 0

    def counting_fit(
        y_treatment: np.ndarray,
        y_control: np.ndarray,
        adjustments: tuple[Adjustment, ...],
    ) -> FittedWinsorization | None:
        nonlocal call_count
        call_count += 1
        return original(y_treatment, y_control, adjustments)

    monkeypatch.setattr(experiment_module, "fit_winsorization", counting_fit)
    make_experiment().analyze(
        adjustment=Winsorization(upper=0.01),
        n_resamples=40,
        seed=8,
    )

    assert call_count == 1


def test_compare_adjustments_returns_plain_and_cuped_analyses() -> None:
    comparison = make_experiment().compare_adjustments(n_resamples=40, seed=4)

    assert comparison.to_polars()["adjustments"].to_list() == [[], ["cuped"]]
    assert comparison.to_pandas().shape[0] == 2
    assert len(comparison.summary()) == 2
    assert len(comparison.as_dict()["results"]) == 2


def test_compare_adjustments_supports_private_ancova2_path() -> None:
    from kinkajou.adjustments import _RegressionAdjustment

    comparison = make_experiment().compare_adjustments(
        adjustments=(None, Cuped(["pre_value"]), _RegressionAdjustment(["pre_value"])),
        n_resamples=40,
        seed=4,
    )

    frame = comparison.to_polars()
    assert frame["adjustments"].to_list() == [[], ["cuped"], ["regression_adjustment"]]
    assert comparison.results[0].adjustment_coefficients == ()
    assert [coefficient.scope for coefficient in comparison.results[1].adjustment_coefficients] == ["common"]
    assert [coefficient.scope for coefficient in comparison.results[2].adjustment_coefficients] == [
        "control",
        "treatment",
    ]
    assert "cuped_theta" not in comparison.results[1].as_dict()


def test_multivariate_cuped_coefficients_are_serialized() -> None:
    frame = unit_frame().with_columns(pl.Series("pre_orders", [2.0, 1.0, 3.0, 0.0]))
    result = make_experiment(frame, covariates=["pre_value", "pre_orders"]).analyze(
        adjustment=Cuped(["pre_value", "pre_orders"]),
        n_resamples=40,
        seed=5,
    )

    assert [coefficient.covariate for coefficient in result.adjustment_coefficients] == [
        "pre_value",
        "pre_orders",
    ]
    assert len(result.as_dict()["adjustment_coefficients"]) == 2
    assert result.to_polars()["adjustment_coefficients"].list.len().item() == 2


def test_relative_effect_is_explicitly_undefined_for_zero_control_mean() -> None:
    frame = pl.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "pre_value": [0.0, 0.0, 0.0, 0.0],
            "post_value": [0.0, 0.0, 1.0, 2.0],
            "variant": ["control", "control", "treatment", "treatment"],
        }
    )
    result = make_experiment(frame).analyze(n_resamples=40, seed=3)

    assert result.absolute_effect == 1.5
    assert result.relative_effect is None
    assert result.relative_ci_low is None
    assert result.relative_effect_status == "undefined_control_mean"


def test_relative_interval_survives_rare_zero_control_resamples() -> None:
    control = np.array([0.0] * 5 + [1.0] * 5)
    treatment = np.array([0.0] * 5 + [1.1] * 5)
    frame = pl.DataFrame(
        {
            "customer_id": np.arange(20),
            "pre_value": np.zeros(20),
            "post_value": np.concatenate([control, treatment]),
            "variant": ["control"] * 10 + ["treatment"] * 10,
        }
    )

    result = make_experiment(frame).analyze(n_resamples=9_999, seed=4)

    assert result.invalid_relative_resamples > 0
    assert result.invalid_relative_resample_fraction < 0.025
    assert result.relative_effect_status == "ok"
    assert result.relative_ci_low is not None
    assert result.relative_ci_high is not None


def test_bootstrap_rejects_underresolved_requests() -> None:
    with pytest.raises(ValueError, match="at least 40"):
        make_experiment().analyze(n_resamples=1)
