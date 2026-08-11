"""Experimental-unit data containers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import narwhals as nw
import numpy as np
import polars as pl

UNIT_ID = "unit_id"
VARIANT = "variant"
IS_TREATMENT = "is_treatment"
POST_VALUE = "post_value"
REQUIRED_COLUMNS = (UNIT_ID, VARIANT, IS_TREATMENT, POST_VALUE)
RESERVED_COLUMNS = frozenset(REQUIRED_COLUMNS)


@dataclass(frozen=True)
class ExperimentData:
    """A validated experimental-unit table."""

    frame: pl.DataFrame
    covariates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize and validate the unit-level frame."""
        frame = _to_polars(self.frame)
        covariates = normalize_covariates(self.covariates)
        missing = [column for column in (*REQUIRED_COLUMNS, *covariates) if column not in frame.columns]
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
            pl.col(POST_VALUE).cast(pl.Float64),
            *(pl.col(column).cast(pl.Float64) for column in covariates),
        )
        if normalized.select(pl.col(POST_VALUE).is_null().any()).item():
            raise ValueError("Post-period outcomes must not contain missing values.")
        if normalized.select(~pl.col(POST_VALUE).is_finite().all()).item():
            raise ValueError("Post-period outcomes must contain only finite values.")
        for column in covariates:
            if normalized.select(pl.col(column).is_null().any()).item():
                raise ValueError(f"Covariate '{column}' must not contain missing values.")
            if normalized.select(~pl.col(column).is_finite().all()).item():
                raise ValueError(f"Covariate '{column}' must contain only finite values.")
        treatment_count = normalized.filter(pl.col(IS_TREATMENT)).height
        control_count = normalized.filter(~pl.col(IS_TREATMENT)).height
        if treatment_count == 0:
            raise ValueError("Experiment data has no treatment units.")
        if control_count == 0:
            raise ValueError("Experiment data has no control units.")

        object.__setattr__(self, "frame", normalized)
        object.__setattr__(self, "covariates", covariates)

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
        covariates: Sequence[str] | None = None,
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
            covariates: Optional columns containing pre-period covariates.

        Returns:
            Validated data with the package's normalized column names.

        Raises:
            TypeError: If `data` cannot be converted to Polars.
            ValueError: If required columns or valid experiment arms are
                missing, or if the unit-level contract is violated.
        """
        frame = _to_polars(data)
        covariate_names = normalize_covariates(covariates)
        role_overlap = [name for name in covariate_names if name in {unit_col, treatment_col, outcome_col}]
        if role_overlap:
            columns = ", ".join(role_overlap)
            raise ValueError(f"Covariates must not duplicate unit, treatment, or outcome columns: {columns}.")
        required = [unit_col, treatment_col, outcome_col, *covariate_names]
        _require_columns(frame, required)

        frame = frame.filter(pl.col(treatment_col).is_in([control_value, treatment_value]))
        if frame.height == 0:
            raise ValueError("No rows matched the requested control or treatment values.")
        normalized = frame.select(
            pl.col(unit_col).alias(UNIT_ID),
            pl.col(treatment_col).alias(VARIANT),
            (pl.col(treatment_col) == treatment_value).alias(IS_TREATMENT),
            pl.col(outcome_col).alias(POST_VALUE),
            *(pl.col(column) for column in covariate_names),
        )
        return cls(normalized, covariates=covariate_names)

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
            Treatment outcomes, control outcomes, treatment covariate matrix,
            and control covariate matrix, in that order.
        """
        treatment = self.frame.filter(pl.col(IS_TREATMENT))
        control = self.frame.filter(~pl.col(IS_TREATMENT))
        y_t = treatment[POST_VALUE].to_numpy().astype(float)
        y_c = control[POST_VALUE].to_numpy().astype(float)
        if self.covariates:
            x_t = treatment.select(self.covariates).to_numpy().astype(float)
            x_c = control.select(self.covariates).to_numpy().astype(float)
        else:
            x_t = np.empty((treatment.height, 0), dtype=float)
            x_c = np.empty((control.height, 0), dtype=float)
        return y_t, y_c, x_t, x_c


def normalize_covariates(covariates: Sequence[str] | None) -> tuple[str, ...]:
    """Return validated covariate names as an immutable tuple."""
    if covariates is None:
        return ()
    if isinstance(covariates, str):
        raise TypeError("covariates must be a sequence of column names, not a string.")
    names = tuple(covariates)
    if any(not isinstance(name, str) or not name for name in names):
        raise TypeError("covariates must contain non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("covariates must not contain duplicate column names.")
    reserved = [name for name in names if name in RESERVED_COLUMNS]
    if reserved:
        raise ValueError(f"Covariate names conflict with reserved columns: {', '.join(reserved)}.")
    return names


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
