"""Result objects returned by the public API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import polars as pl


@dataclass(frozen=True)
class AdjustmentCoefficient:
    """One fitted coefficient from a covariate adjustment."""

    adjustment: Literal["cuped", "regression_adjustment"]
    covariate: str
    scope: Literal["common", "control", "treatment"]
    value: float

    def as_dict(self) -> dict[str, str | float]:
        """Return the coefficient as a serializable dictionary."""
        return {
            "adjustment": self.adjustment,
            "covariate": self.covariate,
            "scope": self.scope,
            "value": self.value,
        }


@dataclass(frozen=True)
class AnalysisResult:
    """Bootstrap estimates and metadata for one analysis."""

    adjustments: tuple[str, ...]
    mean_control: float
    mean_treatment: float
    absolute_effect: float
    relative_effect: float | None
    absolute_ci_low: float | None
    absolute_ci_high: float | None
    relative_ci_low: float | None
    relative_ci_high: float | None
    relative_effect_status: str
    invalid_relative_resamples: int
    invalid_relative_resample_fraction: float
    adjustment_coefficients: tuple[AdjustmentCoefficient, ...]
    winsorization_lower_fraction: float | None
    winsorization_upper_fraction: float | None
    winsorization_lower_value: float | None
    winsorization_upper_value: float | None
    alpha: float
    n_resamples: int
    n_treatment: int
    n_control: int
    seed: int | None
    interval_method: str
    resampling_scheme: str

    def as_dict(self) -> dict[str, Any]:
        """Return all result fields as a plain dictionary."""
        return {
            "adjustments": list(self.adjustments),
            "mean_control": self.mean_control,
            "mean_treatment": self.mean_treatment,
            "absolute_effect": self.absolute_effect,
            "relative_effect": self.relative_effect,
            "absolute_ci_low": self.absolute_ci_low,
            "absolute_ci_high": self.absolute_ci_high,
            "relative_ci_low": self.relative_ci_low,
            "relative_ci_high": self.relative_ci_high,
            "relative_effect_status": self.relative_effect_status,
            "invalid_relative_resamples": self.invalid_relative_resamples,
            "invalid_relative_resample_fraction": self.invalid_relative_resample_fraction,
            "adjustment_coefficients": [coefficient.as_dict() for coefficient in self.adjustment_coefficients],
            "winsorization_lower_fraction": self.winsorization_lower_fraction,
            "winsorization_upper_fraction": self.winsorization_upper_fraction,
            "winsorization_lower_value": self.winsorization_lower_value,
            "winsorization_upper_value": self.winsorization_upper_value,
            "alpha": self.alpha,
            "n_resamples": self.n_resamples,
            "n_treatment": self.n_treatment,
            "n_control": self.n_control,
            "seed": self.seed,
            "interval_method": self.interval_method,
            "resampling_scheme": self.resampling_scheme,
        }

    def summary(self) -> dict[str, Any]:
        """Return a serializable summary of the analysis."""
        return self.as_dict()

    def to_polars(self) -> pl.DataFrame:
        """Return the analysis as a one-row Polars dataframe."""
        return pl.DataFrame([self.as_dict()])

    def to_pandas(self) -> Any:
        """Return the analysis as a one-row pandas dataframe."""
        return self.to_polars().to_pandas()


@dataclass(frozen=True)
class PowerResult:
    """Power estimates for one or more per-arm sample sizes."""

    rows: list[dict[str, Any]]

    def as_dicts(self) -> list[dict[str, Any]]:
        """Return a shallow copy of the power-result rows."""
        return list(self.rows)

    def to_polars(self) -> pl.DataFrame:
        """Return the power estimates as a Polars dataframe."""
        return pl.DataFrame(self.rows)

    def to_pandas(self) -> Any:
        """Return the power estimates as a pandas dataframe."""
        return self.to_polars().to_pandas()


@dataclass(frozen=True)
class AdjustmentComparisonResult:
    """Analysis results for multiple adjustment strategies."""

    results: list[AnalysisResult]

    def as_dict(self) -> dict[str, Any]:
        """Return the comparison as a nested plain dictionary."""
        return {"results": [result.as_dict() for result in self.results]}

    def summary(self) -> list[dict[str, Any]]:
        """Return one serializable summary per adjustment strategy."""
        return [result.as_dict() for result in self.results]

    def to_polars(self) -> pl.DataFrame:
        """Return one Polars row per adjustment strategy."""
        return pl.DataFrame(self.summary())

    def to_pandas(self) -> Any:
        """Return one pandas row per adjustment strategy."""
        return self.to_polars().to_pandas()
