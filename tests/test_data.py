"""Tests for local unit-data normalization and validation."""

from __future__ import annotations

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
