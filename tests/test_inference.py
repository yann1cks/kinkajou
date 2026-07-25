"""Tests for bootstrap, permutation, and analysis results."""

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
    assert scaled.cuped_theta is not None
    assert original.cuped_theta is not None
    assert scaled.cuped_theta * 1e-8 == pytest.approx(original.cuped_theta)


def test_analyze_bootstrap_and_result_conversions_are_reproducible() -> None:
    exp = make_experiment()
    adjustments = [Winsorization(upper=0.01), Cuped()]

    first = exp.analyze(adjustment=adjustments, inference="bootstrap", n_resamples=100, seed=10)
    second = exp.analyze(adjustment=adjustments, inference="bootstrap", n_resamples=100, seed=10)

    assert first.as_dict() == second.as_dict()
    assert first.absolute_ci_low is not None
    assert first.absolute_ci_high is not None
    assert first.relative_ci_low is not None
    assert first.relative_ci_high is not None
    assert first.relative_effect == pytest.approx(first.absolute_effect / first.mean_control)
    assert first.cuped_theta is not None
    assert first.adjustments == ("winsorization", "cuped")
    assert first.winsorization_lower_fraction == 0.0
    assert first.winsorization_upper_fraction == 0.01
    assert first.alternative == "two-sided"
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

    def counting_cuped(*args: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        nonlocal call_count
        call_count += 1
        return original(*args)

    monkeypatch.setattr(adjustment_module, "cuped_adjust", counting_cuped)
    make_experiment().analyze(adjustment=Cuped(), n_resamples=40, seed=8)

    assert call_count == 41


@pytest.mark.parametrize(
    ("inference", "n_resamples"),
    [("bootstrap", 40), ("permutation", 20)],
)
def test_winsorization_is_fitted_once_before_resampling(
    monkeypatch: pytest.MonkeyPatch,
    inference: str,
    n_resamples: int,
) -> None:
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
        inference=inference,
        n_resamples=n_resamples,
        seed=8,
    )

    assert call_count == 1


def test_analyze_permutation_is_reproducible_and_uses_plus_one_correction() -> None:
    exp = make_experiment()

    result = exp.analyze(adjustment=Cuped(), inference="permutation", n_resamples=20, seed=7)
    again = exp.analyze(adjustment=Cuped(), inference="permutation", n_resamples=20, seed=7)

    assert result.as_dict() == again.as_dict()
    assert result.p_value is not None
    assert result.p_value >= 1 / 21
    assert result.test_statistic is not None
    assert result.absolute_ci_low is None


def test_compare_adjustments_returns_plain_and_cuped_analyses() -> None:
    comparison = make_experiment().compare_adjustments(n_resamples=40, seed=4)

    assert comparison.to_polars()["adjustments"].to_list() == [[], ["cuped"]]
    assert len(comparison.as_dict()["results"]) == 2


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


def test_bootstrap_rejects_one_sided_and_underresolved_requests() -> None:
    with pytest.raises(ValueError, match="only alternative='two-sided'"):
        make_experiment().analyze(alternative="greater", n_resamples=40)
    with pytest.raises(ValueError, match="at least 40"):
        make_experiment().analyze(n_resamples=1)
