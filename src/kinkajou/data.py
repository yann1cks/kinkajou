"""Experimental-unit data containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import narwhals as nw
import numpy as np
import polars as pl

UNIT_ID = "unit_id"
VARIANT = "variant"
IS_TREATMENT = "is_treatment"
PRE_VALUE = "pre_value"
POST_VALUE = "post_value"
REQUIRED_COLUMNS = (UNIT_ID, VARIANT, IS_TREATMENT, PRE_VALUE, POST_VALUE)


@dataclass(frozen=True)
class ExperimentData:
    """A validated experimental-unit table."""

    frame: pl.DataFrame

    def __post_init__(self) -> None:
        """Normalize and validate the unit-level frame."""
        frame = _to_polars(self.frame)
        missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if missing:
            message = f"Unit-level data is missing required columns: {', '.join(missing)}."
            raise ValueError(message)
        if frame.height == 0:
            raise ValueError("Unit-level data must contain at least one unit.")
        if frame.select(pl.col(UNIT_ID).is_null().any()).item():
            raise ValueError("Unit-level data must not contain missing unit identifiers.")
        if frame.select(pl.col(UNIT_ID).is_duplicated().any()).item():
            raise ValueError("Unit-level data must have exactly one row per unit.")

        normalized = frame.select(
            pl.col(UNIT_ID),
            pl.col(VARIANT),
            pl.col(IS_TREATMENT).cast(pl.Boolean),
            pl.col(PRE_VALUE).cast(pl.Float64),
            pl.col(POST_VALUE).cast(pl.Float64),
        )
        if normalized.select(pl.col(POST_VALUE).is_null().any()).item():
            raise ValueError("Post-period outcomes must not contain missing values.")
        if normalized.select(~pl.col(POST_VALUE).is_finite().all()).item():
            raise ValueError("Post-period outcomes must contain only finite values.")
        treatment_count = normalized.filter(pl.col(IS_TREATMENT)).height
        control_count = normalized.filter(~pl.col(IS_TREATMENT)).height
        if treatment_count == 0:
            raise ValueError("Experiment data has no treatment units.")
        if control_count == 0:
            raise ValueError("Experiment data has no control units.")

        object.__setattr__(self, "frame", normalized)

    @classmethod
    def from_units(
        cls,
        data: Any,
        *,
        unit_col: str,
        treatment_col: str,
        outcome_col: str,
        control_value: Any,
        treatment_value: Any,
        covariate_col: str | None = None,
    ) -> ExperimentData:
        """Create normalized data from one row per experimental unit.

        Args:
            data: Eager Narwhals-compatible, Arrow-compatible, or Polars
                dataframe.
            unit_col: Column containing unique experimental-unit identifiers.
            treatment_col: Column containing arm labels.
            outcome_col: Column containing post-period outcomes.
            control_value: Value identifying control units.
            treatment_value: Value identifying treatment units.
            covariate_col: Optional column containing pre-period outcomes.

        Returns:
            Validated data with the package's normalized column names.

        Raises:
            TypeError: If `data` cannot be converted to Polars.
            ValueError: If required columns or valid experiment arms are
                missing, or if the unit-level contract is violated.
        """
        frame = _to_polars(data)
        required = [unit_col, treatment_col, outcome_col]
        if covariate_col is not None:
            required.append(covariate_col)
        _require_columns(frame, required)

        frame = frame.filter(pl.col(treatment_col).is_in([control_value, treatment_value]))
        if frame.height == 0:
            raise ValueError("No rows matched the requested control or treatment values.")
        pre_value = (
            pl.col(covariate_col).alias(PRE_VALUE)
            if covariate_col is not None
            else pl.lit(None, dtype=pl.Float64).alias(PRE_VALUE)
        )
        normalized = frame.select(
            pl.col(unit_col).alias(UNIT_ID),
            pl.col(treatment_col).alias(VARIANT),
            (pl.col(treatment_col) == treatment_value).alias(IS_TREATMENT),
            pre_value,
            pl.col(outcome_col).alias(POST_VALUE),
        )
        return cls(normalized)

    @property
    def n_treatment(self) -> int:
        """Return the number of treatment units."""
        return self.frame.filter(pl.col(IS_TREATMENT)).height

    @property
    def n_control(self) -> int:
        """Return the number of control units."""
        return self.frame.filter(~pl.col(IS_TREATMENT)).height

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return outcome and covariate arrays split by experiment arm.

        Returns:
            Treatment outcomes, control outcomes, treatment covariates, and
            control covariates, in that order.
        """
        treatment = self.frame.filter(pl.col(IS_TREATMENT))
        control = self.frame.filter(~pl.col(IS_TREATMENT))
        y_t = treatment[POST_VALUE].to_numpy().astype(float)
        y_c = control[POST_VALUE].to_numpy().astype(float)
        pre_t = treatment[PRE_VALUE].to_numpy().astype(float)
        pre_c = control[PRE_VALUE].to_numpy().astype(float)
        return y_t, y_c, pre_t, pre_c


def _to_polars(df: Any) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pl.LazyFrame):
        return df.collect()
    try:
        return nw.from_native(df, eager_only=True).to_polars()
    except Exception as narwhals_error:
        if hasattr(df, "__arrow_c_stream__"):
            try:
                return nw.from_arrow(df, backend=pl).to_native()
            except Exception:
                pass
        try:
            return pl.DataFrame(df)
        except Exception:
            raise TypeError("Expected an eager Narwhals-compatible or Arrow-compatible dataframe.") from narwhals_error


def _require_columns(frame: pl.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Input dataframe is missing required columns: {', '.join(missing)}.")
