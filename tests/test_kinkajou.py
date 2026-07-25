"""Core tests for kinkajou."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from kinkajou import Cuped, Experiment, Winsorization
from kinkajou.adjustments import apply_adjustments, normalize_adjustments
from kinkajou.cuped import cuped_adjust
from kinkajou.stats import mean_diff, relative_lift, studentized_mean_difference


def unit_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "pre_value": [10.0, 20.0, 8.0, 12.0],
            "post_value": [11.0, 20.5, 9.0, 13.5],
            "variant": ["control", "control", "treatment", "treatment"],
        }
    )


def make_experiment(df: object | None = None) -> Experiment:
    return Experiment.from_units(
        unit_frame() if df is None else df,
        unit_col="customer_id",
        treatment_col="variant",
        outcome_col="post_value",
        covariate_col="pre_value",
        control_value="control",
        treatment_value="treatment",
    )


def test_public_imports() -> None:
    import kinkajou

    assert kinkajou.Experiment is Experiment
    assert kinkajou.Cuped is Cuped
    assert kinkajou.Winsorization is Winsorization
    assert not hasattr(kinkajou, "MetricSpec")


def test_from_units_accepts_polars_and_preserves_zero_outcomes() -> None:
    df = unit_frame().vstack(
        pl.DataFrame(
            {
                "customer_id": [5],
                "pre_value": [3.0],
                "post_value": [0.0],
                "variant": ["treatment"],
            }
        )
    )
    exp = make_experiment(df)

    unit_data = exp.unit_data().sort("unit_id")
    assert unit_data.height == 5
    assert unit_data.filter(pl.col("unit_id") == 5)["post_value"].item() == 0.0


@pytest.mark.parametrize("dataframe_type", ["pandas", "pyarrow"])
def test_from_units_accepts_narwhals_compatible_dataframes(dataframe_type: str) -> None:
    native: object
    if dataframe_type == "pandas":
        native = unit_frame().to_pandas()
    else:
        native = pa.table(unit_frame().to_dict(as_series=False))
    exp = make_experiment(native)

    assert exp.unit_data().height == 4
    assert exp.unit_data()["is_treatment"].sum() == 2


def test_from_units_rejects_missing_outcomes_and_duplicate_units() -> None:
    missing = pl.DataFrame(
        {
            "customer_id": [1, 2],
            "post_value": [1.0, None],
            "variant": ["control", "treatment"],
        }
    )
    with pytest.raises(ValueError, match="must not contain missing"):
        Experiment.from_units(
            missing,
            unit_col="customer_id",
            treatment_col="variant",
            outcome_col="post_value",
            control_value="control",
            treatment_value="treatment",
        )

    duplicate = unit_frame().vstack(unit_frame().slice(0, 1))
    with pytest.raises(ValueError, match="one row per unit"):
        Experiment.from_units(
            duplicate,
            unit_col="customer_id",
            treatment_col="variant",
            outcome_col="post_value",
            covariate_col="pre_value",
            control_value="control",
            treatment_value="treatment",
        )


def test_statistics_match_hand_calculations() -> None:
    treatment = np.array([4.0, 6.0, 8.0])
    control = np.array([1.0, 2.0, 3.0])

    assert mean_diff(treatment, control) == 4.0
    assert relative_lift(treatment, control) == 2.0
    expected_studentized = 4.0 / math.sqrt(np.var(treatment, ddof=1) / 3 + np.var(control, ddof=1) / 3)
    assert studentized_mean_difference(treatment, control) == pytest.approx(expected_studentized)
    assert math.isinf(studentized_mean_difference(np.array([2.0, 2.0]), np.array([1.0, 1.0])))


def test_relative_lift_rejects_zero_control_mean() -> None:
    with pytest.raises(ValueError, match="control mean is zero"):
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
    make_experiment().analyze(adjustment=Cuped(), n_resamples=12, seed=8)

    assert call_count == 13


def test_analyze_permutation_is_reproducible_and_uses_plus_one_correction() -> None:
    exp = make_experiment()

    result = exp.analyze(adjustment=Cuped(), inference="permutation", n_resamples=20, seed=7)
    again = exp.analyze(adjustment=Cuped(), inference="permutation", n_resamples=20, seed=7)

    assert result.as_dict() == again.as_dict()
    assert result.p_value is not None
    assert result.p_value >= 1 / 21
    assert result.test_statistic is not None
    assert result.absolute_ci_low is None


def test_compare_adjustments_returns_unadjusted_and_cuped() -> None:
    comparison = make_experiment().compare_adjustments(n_resamples=20, seed=4)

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
    result = make_experiment(frame).analyze(n_resamples=20, seed=3)

    assert result.absolute_effect == 1.5
    assert result.relative_effect is None
    assert result.relative_ci_low is None
    assert result.relative_effect_status == "undefined_control_mean"


def synthetic_power_frame(seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 80
    customer_id = np.arange(n * 2)
    variants = np.array(["control"] * n + ["treatment"] * n)
    pre = rng.gamma(shape=5.0, scale=2.0, size=n * 2)
    post = pre + rng.normal(0.0, 1.0, size=n * 2)
    return pl.DataFrame(
        {
            "customer_id": customer_id,
            "pre_value": pre,
            "post_value": post,
            "variant": variants,
        }
    )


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
        n_resamples=30,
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
        n_resamples=30,
        seed=99,
    )

    assert result.as_dicts() == again.as_dicts()
    assert result.to_polars().height == 2
    assert set(result.to_polars()["sample_size_per_group"].to_list()) == {8, 12}
    assert result.to_polars()["simulated_total_effect"].to_list() == pytest.approx([2.0, 2.0])
    assert result.to_polars()["effect_interpretation"].to_list() == ["total", "total"]


def test_from_units_keeps_custom_ibis_query_lazy_until_collection() -> None:
    import ibis

    con = ibis.duckdb.connect()
    events_df = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "event_ts": [
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
            ],
            "revenue": [10.0, 11.0, 20.0, 20.5, 8.0, 9.0, 12.0, 13.5],
        }
    )
    assignments_df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "variant": ["control", "control", "treatment", "treatment"],
        }
    )
    events = con.create_table("events_test", events_df)
    assignments = con.create_table("assignments_test", assignments_df)

    pre_events = events.filter((events.event_ts >= "2026-01-01") & (events.event_ts < "2026-02-01"))
    pre = pre_events.group_by("customer_id").aggregate(pre_value=pre_events.revenue.sum())
    post_events = events.filter((events.event_ts >= "2026-02-01") & (events.event_ts < "2026-03-01"))
    post = post_events.group_by("customer_id").aggregate(post_value=post_events.revenue.sum())
    assigned_pre = assignments.left_join(pre, "customer_id")
    units = assigned_pre.left_join(post, "customer_id").select(
        assigned_pre.customer_id,
        assigned_pre.variant,
        assigned_pre.pre_value,
        post.post_value,
    )

    exp = Experiment.from_units(
        units,
        unit_col="customer_id",
        treatment_col="variant",
        outcome_col="post_value",
        covariate_col="pre_value",
        control_value="control",
        treatment_value="treatment",
    )

    assert exp.data is None
    assert "SELECT" in exp.sql().upper()
    assert "SUM" in exp.sql().upper()
    assert exp.collect().sort("unit_id").select("pre_value", "post_value").to_dict(as_series=False) == {
        "pre_value": [10.0, 20.0, 8.0, 12.0],
        "post_value": [11.0, 20.5, 9.0, 13.5],
    }
