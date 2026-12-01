"""Tests for local unit-data normalization and validation."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
import pyarrow as pa
import pytest

from kinkajou import Experiment
from tests.factories import make_experiment, unit_frame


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
    with pytest.raises(ValueError, match="no Ibis query"):
        exp.query()
    with pytest.raises(ValueError, match="no Ibis query"):
        exp.sql()
    with pytest.raises(ValueError, match="no Ibis query"):
        exp.materialize("not_available")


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
            covariates=["pre_value"],
            control_value="control",
            treatment_value="treatment",
        )


def test_from_units_preserves_multiple_named_covariates() -> None:
    frame = unit_frame().with_columns((pl.col("pre_value") / 2.0).alias("pre_orders"))
    experiment = make_experiment(frame, covariates=["pre_value", "pre_orders"])

    assert experiment.data is not None
    assert experiment.data.covariates == ("pre_value", "pre_orders")
    y_t, y_c, x_t, x_c = experiment.data.arrays()
    assert y_t.shape == (2,)
    assert y_c.shape == (2,)
    assert x_t.shape == (2, 2)
    assert x_c.shape == (2, 2)
    assert experiment.unit_data().columns == [
        "unit_id",
        "variant",
        "is_treatment",
        "post_value",
        "pre_value",
        "pre_orders",
    ]


@pytest.mark.parametrize(
    ("covariates", "error", "message"),
    [
        (["pre_value", "pre_value"], ValueError, "duplicate"),
        ("pre_value", TypeError, "sequence"),
        (["missing"], ValueError, "missing required"),
        (["post_value"], ValueError, "reserved"),
        (["customer_id"], ValueError, "must not duplicate"),
    ],
)
def test_from_units_rejects_invalid_covariate_configuration(
    covariates: Sequence[str],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        Experiment.from_units(
            unit_frame(),
            unit_col="customer_id",
            treatment_col="variant",
            outcome_col="post_value",
            covariates=covariates,
            control_value="control",
            treatment_value="treatment",
        )


@pytest.mark.parametrize("bad_value", [None, float("inf")])
def test_from_units_rejects_invalid_covariate_values(bad_value: float | None) -> None:
    frame = unit_frame().with_columns(
        pl.when(pl.col("customer_id") == 1).then(pl.lit(bad_value)).otherwise(pl.col("pre_value")).alias("pre_value")
    )
    with pytest.raises(ValueError, match="Covariate 'pre_value'"):
        make_experiment(frame)
