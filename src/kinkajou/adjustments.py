"""Composable outcome and covariate adjustments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kinkajou.cuped import cuped_adjust
from kinkajou.regression import regression_adjust
from kinkajou.results import AdjustmentCoefficient


@dataclass(frozen=True, init=False)
class Winsorization:
    """Cap a common fraction of the pooled outcome distribution at each tail.

    ``lower`` and ``upper`` are fractions in ``[0, 1)``. For example,
    ``Winsorization(lower=0.0, upper=0.01)`` caps both treatment and control
    outcomes at the pooled 99th percentile. ``Winsorization(0.01)`` is a
    symmetric shorthand that caps both tails at one percent.
    """

    lower: float
    upper: float

    def __init__(
        self,
        fraction: float | None = None,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        """Initialize pooled winsorization fractions.

        Args:
            fraction: Fraction to cap at both tails.
            lower: Fraction to cap at the lower tail.
            upper: Fraction to cap at the upper tail.

        Raises:
            ValueError: If symmetric and explicit fractions are combined, or
                if any fraction is invalid.
        """
        if fraction is not None and (lower is not None or upper is not None):
            raise ValueError("Use either a symmetric fraction or explicit lower and upper fractions.")
        if fraction is not None:
            lower_value = fraction
            upper_value = fraction
        else:
            lower_value = 0.0 if lower is None else lower
            upper_value = 0.0 if upper is None else upper
        object.__setattr__(self, "lower", lower_value)
        object.__setattr__(self, "upper", upper_value)
        self.__post_init__()

    def __post_init__(self) -> None:
        """Validate the configured tail fractions."""
        if not 0.0 <= self.lower < 1.0:
            raise ValueError("Winsorization lower must be between 0 and 1.")
        if not 0.0 <= self.upper < 1.0:
            raise ValueError("Winsorization upper must be between 0 and 1.")
        if self.lower + self.upper >= 1.0:
            raise ValueError("Winsorization lower and upper fractions must sum to less than 1.")


@dataclass(frozen=True, init=False)
class Cuped:
    """Apply CUPED with the variance-optimal weighted within-arm coefficient."""

    covariates: tuple[str, ...] | None

    def __init__(self, covariates: Sequence[str] | None = None) -> None:
        """Initialize CUPED with an optional explicit covariate subset."""
        object.__setattr__(self, "covariates", _normalize_selected_covariates(covariates, allow_none=True))


@dataclass(frozen=True, init=False)
class _RegressionAdjustment:
    """Apply private fully interacted ANCOVA2 covariate adjustment."""

    covariates: tuple[str, ...]

    def __init__(self, covariates: Sequence[str]) -> None:
        """Initialize regression adjustment with explicit covariates."""
        normalized = _normalize_selected_covariates(covariates, allow_none=False)
        if normalized is None:  # pragma: no cover - narrowed by allow_none
            raise TypeError("Regression adjustment requires explicit covariates.")
        object.__setattr__(self, "covariates", normalized)


type CovariateAdjustment = Cuped | _RegressionAdjustment
type Adjustment = Winsorization | CovariateAdjustment
type AdjustmentInput = Adjustment | str | Sequence[Adjustment | str] | None


@dataclass(frozen=True)
class FittedWinsorization:
    """Numeric cutoffs fitted from the pooled observed outcomes."""

    adjustment: Winsorization
    lower_value: float | None
    upper_value: float | None


@dataclass(frozen=True)
class AdjustmentResult:
    """Adjusted arrays and the quantities needed to interpret their effect."""

    treatment: np.ndarray
    control: np.ndarray
    mean_treatment: float
    mean_control: float
    adjustment_coefficients: tuple[AdjustmentCoefficient, ...]
    winsorization_lower_fraction: float | None
    winsorization_upper_fraction: float | None
    winsorization_lower_value: float | None
    winsorization_upper_value: float | None

    @property
    def absolute_effect(self) -> float:
        """Return the adjusted treatment-minus-control mean difference."""
        return float(np.mean(self.treatment) - np.mean(self.control))

    @property
    def relative_effect(self) -> float | None:
        """Return the effect relative to a positive control mean, if defined."""
        return _safe_relative_effect(self.absolute_effect, self.mean_control)


def normalize_adjustments(adjustment: AdjustmentInput) -> tuple[Adjustment, ...]:
    """Normalize convenience forms into a validated ordered adjustment tuple."""
    if adjustment is None:
        values: list[Adjustment | str] = []
    elif isinstance(adjustment, (str, Winsorization, Cuped, _RegressionAdjustment)):
        values = [adjustment]
    elif isinstance(adjustment, Sequence):
        values = list(adjustment)
    else:
        raise TypeError("adjustment must be None, an adjustment object, 'cuped', or a list of adjustments.")

    normalized: list[Adjustment] = []
    for value in values:
        if isinstance(value, str):
            if value == "cuped":
                normalized.append(Cuped())
            else:
                raise ValueError("Unknown adjustment. Expected 'cuped' or an adjustment object.")
        elif isinstance(value, (Winsorization, Cuped, _RegressionAdjustment)):
            normalized.append(value)
        else:
            raise TypeError("Adjustment lists may only contain adjustment objects or 'cuped'.")

    if sum(isinstance(value, Winsorization) for value in normalized) > 1:
        raise ValueError("At most one Winsorization adjustment may be applied.")
    covariate_adjustments = [value for value in normalized if isinstance(value, (Cuped, _RegressionAdjustment))]
    if len(covariate_adjustments) > 1:
        raise ValueError("At most one CUPED or regression covariate adjustment may be applied.")
    if any(isinstance(value, (Cuped, _RegressionAdjustment)) for value in normalized[:-1]):
        raise ValueError("Covariate adjustment must be the final adjustment in the adjustment list.")
    return tuple(normalized)


def adjustment_names(adjustments: tuple[Adjustment, ...]) -> tuple[str, ...]:
    """Return stable public names for an adjustment pipeline."""
    names = []
    for value in adjustments:
        if isinstance(value, Winsorization):
            names.append("winsorization")
        elif isinstance(value, Cuped):
            names.append("cuped")
        else:
            names.append("regression_adjustment")
    return tuple(names)


def apply_adjustments(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    covariates_treatment: np.ndarray,
    covariates_control: np.ndarray,
    covariate_names: tuple[str, ...],
    adjustments: tuple[Adjustment, ...],
    *,
    fitted_winsorization: FittedWinsorization | None = None,
) -> AdjustmentResult:
    """Fit and apply an ordered adjustment pipeline to one sample."""
    y_t = np.asarray(y_treatment, dtype=float).copy()
    y_c = np.asarray(y_control, dtype=float).copy()
    x_t = np.asarray(covariates_treatment, dtype=float)
    x_c = np.asarray(covariates_control, dtype=float)

    lower_value: float | None = None
    upper_value: float | None = None
    lower_fraction: float | None = None
    upper_fraction: float | None = None
    coefficients: list[AdjustmentCoefficient] = []
    report_y_t = y_t
    report_y_c = y_c

    for adjustment in adjustments:
        if isinstance(adjustment, Winsorization):
            fitted = fitted_winsorization or fit_winsorization(y_t, y_c, adjustments)
            if fitted is None or fitted.adjustment != adjustment:
                raise ValueError("Fitted winsorization does not match the requested adjustment.")
            y_t, y_c = apply_fitted_winsorization(y_t, y_c, fitted)
            lower_value = fitted.lower_value
            upper_value = fitted.upper_value
            lower_fraction = adjustment.lower
            upper_fraction = adjustment.upper
            report_y_t = y_t
            report_y_c = y_c
        elif isinstance(adjustment, Cuped):
            selected_names, selected_t, selected_c = _select_covariates(
                adjustment.covariates,
                covariate_names,
                x_t,
                x_c,
                adjustment_name="CUPED",
            )
            y_t, y_c, fitted_coefficients = cuped_adjust(y_t, y_c, selected_t, selected_c)
            coefficients.extend(
                AdjustmentCoefficient("cuped", name, "common", float(value))
                for name, value in zip(selected_names, fitted_coefficients, strict=True)
            )
        elif isinstance(adjustment, _RegressionAdjustment):
            selected_names, selected_t, selected_c = _select_covariates(
                adjustment.covariates,
                covariate_names,
                x_t,
                x_c,
                adjustment_name="Regression adjustment",
            )
            y_t, y_c, slopes_t, slopes_c = regression_adjust(y_t, y_c, selected_t, selected_c)
            coefficients.extend(
                AdjustmentCoefficient("regression_adjustment", name, "control", float(value))
                for name, value in zip(selected_names, slopes_c, strict=True)
            )
            coefficients.extend(
                AdjustmentCoefficient("regression_adjustment", name, "treatment", float(value))
                for name, value in zip(selected_names, slopes_t, strict=True)
            )

    mean_treatment = float(np.mean(report_y_t))
    mean_control = float(np.mean(report_y_c))
    return AdjustmentResult(
        treatment=y_t,
        control=y_c,
        mean_treatment=mean_treatment,
        mean_control=mean_control,
        adjustment_coefficients=tuple(coefficients),
        winsorization_lower_fraction=lower_fraction,
        winsorization_upper_fraction=upper_fraction,
        winsorization_lower_value=lower_value,
        winsorization_upper_value=upper_value,
    )


def fit_winsorization(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    adjustments: tuple[Adjustment, ...],
) -> FittedWinsorization | None:
    """Fit a common winsorization cutoff from pooled observed outcomes."""
    adjustment = next((value for value in adjustments if isinstance(value, Winsorization)), None)
    if adjustment is None:
        return None

    pooled = np.concatenate([y_treatment, y_control])
    levels: list[float] = []
    if adjustment.lower > 0:
        levels.append(adjustment.lower)
    if adjustment.upper > 0:
        levels.append(1.0 - adjustment.upper)
    values = iter(np.atleast_1d(np.quantile(pooled, levels)).tolist()) if levels else iter(())
    lower_value = float(next(values)) if adjustment.lower > 0 else None
    upper_value = float(next(values)) if adjustment.upper > 0 else None
    return FittedWinsorization(
        adjustment=adjustment,
        lower_value=lower_value,
        upper_value=upper_value,
    )


def apply_fitted_winsorization(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    fitted: FittedWinsorization,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply already-fitted common cutoffs to treatment and control."""
    lower_bound = fitted.lower_value if fitted.lower_value is not None else -np.inf
    upper_bound = fitted.upper_value if fitted.upper_value is not None else np.inf
    return np.clip(y_treatment, lower_bound, upper_bound), np.clip(y_control, lower_bound, upper_bound)


def resampled_adjustments(adjustments: tuple[Adjustment, ...]) -> tuple[Adjustment, ...]:
    """Return adjustments whose parameters must be refitted in each resample."""
    return tuple(value for value in adjustments if not isinstance(value, Winsorization))


def uses_covariate_adjustment(adjustments: tuple[Adjustment, ...]) -> bool:
    """Return whether a pipeline contains CUPED or regression adjustment."""
    return any(isinstance(value, (Cuped, _RegressionAdjustment)) for value in adjustments)


def _normalize_selected_covariates(
    covariates: Sequence[str] | None,
    *,
    allow_none: bool,
) -> tuple[str, ...] | None:
    if covariates is None:
        if allow_none:
            return None
        raise TypeError("Regression adjustment requires explicit covariates.")
    if isinstance(covariates, str):
        raise TypeError("Adjustment covariates must be a sequence of names, not a string.")
    names = tuple(covariates)
    if not names:
        raise ValueError("Adjustment covariates must contain at least one name.")
    if any(not isinstance(name, str) or not name for name in names):
        raise TypeError("Adjustment covariates must contain non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Adjustment covariates must not contain duplicate names.")
    return names


def _select_covariates(
    requested: tuple[str, ...] | None,
    available: tuple[str, ...],
    treatment: np.ndarray,
    control: np.ndarray,
    *,
    adjustment_name: str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    if requested is None:
        if len(available) == 0:
            raise ValueError(f"{adjustment_name} requires at least one configured covariate.")
        if len(available) > 1:
            raise ValueError(
                f"{adjustment_name} has multiple available covariates; select them explicitly with covariates=[...]."
            )
        requested = available
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f"Unknown {adjustment_name.lower()} covariates: {', '.join(unknown)}.")
    indices = [available.index(name) for name in requested]
    return requested, treatment[:, indices], control[:, indices]


def _safe_relative_effect(absolute_effect: float, control_mean: float) -> float | None:
    if control_mean <= 0.0:
        return None
    return float(absolute_effect / control_mean)
