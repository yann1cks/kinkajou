"""Public Experiment API."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from kinkajou.adjustments import (
    Adjustment,
    AdjustmentInput,
    Cuped,
    adjustment_names,
    apply_adjustments,
    fit_winsorization,
    normalize_adjustments,
)
from kinkajou.data import (
    IS_TREATMENT,
    POST_VALUE,
    PRE_VALUE,
    UNIT_ID,
    VARIANT,
    ExperimentData,
)
from kinkajou.resampling import bootstrap_effects, permutation_p_value, relative_status
from kinkajou.results import AdjustmentComparisonResult, AnalysisResult, PowerResult


@dataclass(frozen=True)
class Experiment:
    """A two-arm randomized experiment."""

    data: ExperimentData | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _query: Any | None = None

    def __post_init__(self) -> None:
        if (self.data is None) == (self._query is None):
            raise ValueError("Experiment requires exactly one local dataset or Ibis relation.")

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
    ) -> Experiment:
        metadata = {
            "control_value": control_value,
            "treatment_value": treatment_value,
        }
        if _is_ibis_table(data):
            query = _normalize_ibis_units(
                data,
                unit_col=unit_col,
                treatment_col=treatment_col,
                outcome_col=outcome_col,
                control_value=control_value,
                treatment_value=treatment_value,
                covariate_col=covariate_col,
            )
            metadata["source"] = "ibis"
            return cls(metadata=metadata, _query=query)
        local_data = ExperimentData.from_units(
            data,
            unit_col=unit_col,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            control_value=control_value,
            treatment_value=treatment_value,
            covariate_col=covariate_col,
        )
        metadata["source"] = "local"
        return cls(data=local_data, metadata=metadata)

    def unit_data(self) -> pl.DataFrame:
        return self.collect()

    def query(self) -> Any:
        if self._query is None:
            raise ValueError("This experiment was created from local unit data and has no Ibis query.")
        return self._query

    def sql(self) -> str:
        query = self.query()
        try:
            return str(query.compile())
        except Exception as error:
            raise RuntimeError("The Ibis backend does not support SQL compilation for this query.") from error

    def collect(self) -> pl.DataFrame:
        if self._query is None:
            if self.data is None:
                raise RuntimeError("Experiment has no local data.")
            return self.data.frame
        return self._resolved_data().frame

    def materialize(self, table_name: str, *, overwrite: bool = False) -> Any:
        query = self.query()
        try:
            import ibis

            backend = ibis.get_backend(query)
        except Exception as error:
            raise RuntimeError("Could not identify the Ibis backend for materialization.") from error
        try:
            return backend.create_table(table_name, obj=query, overwrite=overwrite)
        except Exception as error:
            raise RuntimeError("Could not materialize the Ibis query; use sql() or collect() instead.") from error

    def analyze(
        self,
        *,
        adjustment: AdjustmentInput = None,
        inference: str = "bootstrap",
        n_resamples: int = 9999,
        alpha: float = 0.05,
        alternative: str = "two-sided",
        seed: int | None = None,
    ) -> AnalysisResult:
        _validate_analysis_args(inference, n_resamples, alpha, alternative)
        adjustments = normalize_adjustments(adjustment)
        data = self._resolved_data()
        y_t, y_c, pre_t, pre_c = data.arrays()
        return _analyze_arrays(
            y_t,
            y_c,
            pre_t,
            pre_c,
            adjustments=adjustments,
            inference=inference,
            n_resamples=n_resamples,
            alpha=alpha,
            alternative=alternative,
            seed=seed,
        )

    def compare_adjustments(
        self,
        *,
        adjustments: tuple[AdjustmentInput, ...] = (None, Cuped()),
        inference: str = "bootstrap",
        n_resamples: int = 9999,
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> AdjustmentComparisonResult:
        _validate_analysis_args(inference, n_resamples, alpha, "two-sided")
        data = self._resolved_data()
        y_t, y_c, pre_t, pre_c = data.arrays()
        results = []
        for adjustment in adjustments:
            normalized = normalize_adjustments(adjustment)
            results.append(
                _analyze_arrays(
                    y_t,
                    y_c,
                    pre_t,
                    pre_c,
                    adjustments=normalized,
                    inference=inference,
                    n_resamples=n_resamples,
                    alpha=alpha,
                    alternative="two-sided",
                    seed=seed,
                )
            )
        return AdjustmentComparisonResult(results)

    def plan_power(
        self,
        *,
        sample_sizes: list[int],
        target_effect: float,
        effect_mode: str = "relative",
        adjustment: AdjustmentInput = None,
        inference: str = "bootstrap",
        baseline: str = "centered",
        centering: str = "multiplicative",
        n_simulations: int = 500,
        n_resamples: int = 999,
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> PowerResult:
        if effect_mode not in {"relative", "absolute"}:
            raise ValueError("Invalid effect_mode. Expected 'relative' or 'absolute'.")
        if not np.isfinite(target_effect):
            raise ValueError("target_effect must be finite.")
        if effect_mode == "relative" and target_effect < -1.0:
            raise ValueError("A relative target_effect must be greater than or equal to -1.")
        if baseline not in {"centered", "observed"}:
            raise ValueError("Invalid baseline. Expected 'centered' or 'observed'.")
        if centering not in {"additive", "multiplicative"}:
            raise ValueError("Invalid centering. Expected 'additive' or 'multiplicative'.")
        if not isinstance(n_simulations, (int, np.integer)) or isinstance(n_simulations, bool) or n_simulations <= 0:
            raise ValueError("n_simulations must be positive.")
        if not sample_sizes:
            raise ValueError("sample_sizes must contain at least one positive integer.")
        if any(
            not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0 for value in sample_sizes
        ):
            raise ValueError("sample_sizes must contain positive integers.")
        _validate_analysis_args(inference, n_resamples, alpha, "two-sided")
        normalized_adjustments = normalize_adjustments(adjustment)
        rng = np.random.default_rng(seed)
        y_t, y_c, pre_t, pre_c = self._resolved_data().arrays()
        if baseline == "centered":
            base_t, base_c = _center_power_baseline(y_t, y_c, centering)
            if any(isinstance(value, Cuped) for value in normalized_adjustments):
                base_pre_t, base_pre_c = _center_covariate_baseline(pre_t, pre_c)
            else:
                base_pre_t, base_pre_c = pre_t, pre_c
            effect_interpretation = "total"
            resolved_centering = centering
        else:
            base_t, base_c = y_t, y_c
            base_pre_t, base_pre_c = pre_t, pre_c
            effect_interpretation = "incremental"
            resolved_centering = "none"

        if effect_mode == "relative" and (np.mean(base_t) <= 0.0 or np.mean(base_c) <= 0.0):
            raise ValueError("Relative power planning requires positive treatment and control baseline means.")

        injected_effect, planned_effect = _calibrate_power_effect(
            base_t,
            base_c,
            base_pre_t,
            base_pre_c,
            adjustments=normalized_adjustments,
            target_effect=target_effect,
            effect_mode=effect_mode,
            baseline=baseline,
        )

        rows: list[dict[str, Any]] = []
        for sample_size in sample_sizes:
            detections = 0
            for _ in range(n_simulations):
                sim_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                t_idx = rng.integers(0, base_t.size, size=sample_size)
                c_idx = rng.integers(0, base_c.size, size=sample_size)
                sim_t = _inject_effect(base_t[t_idx], injected_effect, effect_mode)
                sim_c = base_c[c_idx].copy()
                result = _analyze_arrays(
                    sim_t,
                    sim_c,
                    base_pre_t[t_idx],
                    base_pre_c[c_idx],
                    adjustments=normalized_adjustments,
                    inference=inference,
                    n_resamples=n_resamples,
                    alpha=alpha,
                    alternative="two-sided",
                    seed=sim_seed,
                )
                if _detected(result, effect_mode):
                    detections += 1
            estimated_power = detections / n_simulations
            rows.append(
                {
                    "sample_size_per_group": sample_size,
                    "estimated_power": estimated_power,
                    "estimated_power_standard_error": math.sqrt(
                        estimated_power * (1.0 - estimated_power) / n_simulations
                    ),
                    "n_simulations": n_simulations,
                    "n_resamples": n_resamples,
                    "target_effect": target_effect,
                    "effect_mode": effect_mode,
                    "effect_interpretation": effect_interpretation,
                    "simulated_total_effect": planned_effect,
                    "calibrated_injected_effect": injected_effect,
                    "baseline": baseline,
                    "centering": resolved_centering,
                    "adjustments": list(adjustment_names(normalized_adjustments)),
                    "inference": inference,
                    "alternative": "two-sided",
                    "interval_method": "percentile" if inference == "bootstrap" else None,
                    "resampling_scheme": "within_arm" if inference == "bootstrap" else "label_permutation",
                    "alpha": alpha,
                    "seed": seed,
                }
            )
        return PowerResult(rows)

    def _resolved_data(self) -> ExperimentData:
        if self.data is not None:
            return self.data
        if self._query is None:
            raise RuntimeError("Experiment has no Ibis query.")
        return ExperimentData(_collect_query(self._query))


def _analyze_arrays(
    y_t: np.ndarray,
    y_c: np.ndarray,
    pre_t: np.ndarray,
    pre_c: np.ndarray,
    *,
    adjustments: tuple[Adjustment, ...],
    inference: str,
    n_resamples: int,
    alpha: float,
    alternative: str,
    seed: int | None,
) -> AnalysisResult:
    """Analyze already-normalized arrays without reconstructing an Experiment."""
    fitted_winsorization = fit_winsorization(y_t, y_c, adjustments)
    estimate = apply_adjustments(
        y_t,
        y_c,
        pre_t,
        pre_c,
        adjustments,
        fitted_winsorization=fitted_winsorization,
    )
    absolute_ci_low: float | None = None
    absolute_ci_high: float | None = None
    relative_ci_low: float | None = None
    relative_ci_high: float | None = None
    effect_status = relative_status(estimate)
    invalid_relative_resamples = 0
    invalid_relative_resample_fraction = 0.0
    test_statistic: float | None = None
    p_value: float | None = None
    interval_method: str | None = None
    if inference == "bootstrap":
        bootstrap = bootstrap_effects(
            y_t,
            y_c,
            pre_t,
            pre_c,
            adjustments=adjustments,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed,
            fitted_winsorization=fitted_winsorization,
        )
        absolute_ci_low = bootstrap.absolute_ci_low
        absolute_ci_high = bootstrap.absolute_ci_high
        relative_ci_low = bootstrap.relative_ci_low
        relative_ci_high = bootstrap.relative_ci_high
        invalid_relative_resamples = bootstrap.invalid_relative_resamples
        invalid_relative_resample_fraction = bootstrap.invalid_relative_resample_fraction
        interval_method = "percentile"
        if effect_status == "ok":
            effect_status = bootstrap.relative_effect_status
        resampling_scheme = "within_arm"
    else:
        permutation = permutation_p_value(
            y_t,
            y_c,
            pre_t,
            pre_c,
            adjustments=adjustments,
            alternative=alternative,
            n_resamples=n_resamples,
            seed=seed,
            fitted_winsorization=fitted_winsorization,
        )
        p_value = permutation.p_value
        test_statistic = permutation.observed_statistic
        resampling_scheme = "label_permutation"

    return AnalysisResult(
        adjustments=adjustment_names(adjustments),
        inference=inference,
        mean_control=estimate.mean_control,
        mean_treatment=estimate.mean_treatment,
        absolute_effect=estimate.absolute_effect,
        relative_effect=estimate.relative_effect,
        absolute_ci_low=absolute_ci_low,
        absolute_ci_high=absolute_ci_high,
        relative_ci_low=relative_ci_low,
        relative_ci_high=relative_ci_high,
        relative_effect_status=effect_status,
        invalid_relative_resamples=invalid_relative_resamples,
        invalid_relative_resample_fraction=invalid_relative_resample_fraction,
        test_statistic=test_statistic,
        p_value=p_value,
        cuped_theta=estimate.cuped_theta,
        winsorization_lower_fraction=estimate.winsorization_lower_fraction,
        winsorization_upper_fraction=estimate.winsorization_upper_fraction,
        winsorization_lower_value=estimate.winsorization_lower_value,
        winsorization_upper_value=estimate.winsorization_upper_value,
        alpha=alpha,
        n_resamples=n_resamples,
        n_treatment=int(y_t.size),
        n_control=int(y_c.size),
        seed=seed,
        alternative=alternative,
        interval_method=interval_method,
        resampling_scheme=resampling_scheme,
    )


def _detected(result: AnalysisResult, effect_mode: str) -> bool:
    if result.inference == "permutation":
        return result.p_value is not None and result.p_value <= result.alpha
    if effect_mode == "relative":
        ci_low = result.relative_ci_low
        ci_high = result.relative_ci_high
    else:
        ci_low = result.absolute_ci_low
        ci_high = result.absolute_ci_high
    if ci_low is None or ci_high is None:
        return False
    return ci_low > 0 or ci_high < 0


def _calibrate_power_effect(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    pre_treatment: np.ndarray,
    pre_control: np.ndarray,
    *,
    adjustments: tuple[Adjustment, ...],
    target_effect: float,
    effect_mode: str,
    baseline: str,
) -> tuple[float, float]:
    """Calibrate raw treatment injection to the final analyzed estimand."""

    def analyzed_effect(injected_effect: float) -> float:
        transformed_treatment = _inject_effect(y_treatment, injected_effect, effect_mode)
        estimate = apply_adjustments(
            transformed_treatment,
            y_control,
            pre_treatment,
            pre_control,
            adjustments,
        )
        effect = estimate.relative_effect if effect_mode == "relative" else estimate.absolute_effect
        if effect is None or not np.isfinite(effect):
            raise ValueError("Power planning could not obtain a finite effect on the analyzed estimand.")
        return effect

    baseline_effect = analyzed_effect(0.0)
    if baseline == "centered":
        desired_effect = target_effect
    elif effect_mode == "relative":
        desired_effect = (1.0 + baseline_effect) * (1.0 + target_effect) - 1.0
    else:
        desired_effect = baseline_effect + target_effect

    injected_effect = _solve_effect_injection(
        analyzed_effect,
        desired_effect,
        initial_step=target_effect,
        effect_mode=effect_mode,
    )
    return injected_effect, analyzed_effect(injected_effect)


def _solve_effect_injection(
    analyzed_effect: Callable[[float], float],
    desired_effect: float,
    *,
    initial_step: float,
    effect_mode: str,
) -> float:
    """Solve a monotone effect-injection problem by bracketing and bisection."""
    at_zero = float(analyzed_effect(0.0))
    if _effects_close(at_zero, desired_effect):
        return 0.0

    residual_zero = at_zero - desired_effect
    direction = 1.0 if residual_zero < 0.0 else -1.0
    minimum_step = 0.01 if effect_mode == "relative" else np.finfo(float).tiny
    step = max(abs(initial_step), abs(residual_zero), minimum_step)
    lower = 0.0
    upper = 0.0
    residual_lower = residual_zero
    residual_upper = residual_zero

    for _ in range(64):
        candidate = direction * step
        if effect_mode == "relative" and candidate < -1.0:
            candidate = -1.0
        residual_candidate = float(analyzed_effect(candidate)) - desired_effect
        if direction > 0.0:
            lower, residual_lower = 0.0, residual_zero
            upper, residual_upper = candidate, residual_candidate
        else:
            lower, residual_lower = candidate, residual_candidate
            upper, residual_upper = 0.0, residual_zero
        if residual_lower == 0.0:
            return lower
        if residual_upper == 0.0:
            return upper
        if (residual_lower < 0.0) != (residual_upper < 0.0):
            break
        if effect_mode == "relative" and candidate == -1.0:
            raise ValueError("The requested effect cannot be reached by scaling treatment outcomes.")
        step *= 2.0
    else:
        raise ValueError("The requested effect cannot be reached after applying the selected adjustments.")

    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        effect_midpoint = float(analyzed_effect(midpoint))
        if _effects_close(effect_midpoint, desired_effect):
            return midpoint
        residual_midpoint = effect_midpoint - desired_effect
        if (residual_lower < 0.0) == (residual_midpoint < 0.0):
            lower = midpoint
            residual_lower = residual_midpoint
        else:
            upper = midpoint
            residual_upper = residual_midpoint
    raise ValueError("The requested effect could not be calibrated to sufficient numerical precision.")


def _effects_close(first: float, second: float) -> bool:
    scale = max(abs(first), abs(second), np.finfo(float).tiny)
    return abs(first - second) <= 1e-10 * scale


def _inject_effect(outcomes: np.ndarray, effect: float, effect_mode: str) -> np.ndarray:
    if effect_mode == "relative":
        return np.asarray(outcomes, dtype=float) * (1.0 + effect)
    return np.asarray(outcomes, dtype=float) + effect


def _validate_analysis_args(
    inference: str,
    n_resamples: int,
    alpha: float,
    alternative: str,
) -> None:
    if inference not in {"bootstrap", "permutation"}:
        raise ValueError("Invalid inference. Expected 'bootstrap' or 'permutation'.")
    if not isinstance(n_resamples, (int, np.integer)) or isinstance(n_resamples, bool) or n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("Invalid alternative. Expected 'two-sided', 'greater', or 'less'.")
    if inference == "bootstrap" and alternative != "two-sided":
        raise ValueError("Bootstrap inference currently supports only alternative='two-sided'.")
    minimum_resamples = math.ceil((2.0 if inference == "bootstrap" else 1.0) / alpha)
    if n_resamples < minimum_resamples:
        raise ValueError(
            f"{inference.capitalize()} inference with alpha={alpha} requires at least {minimum_resamples} resamples."
        )


def _center_power_baseline(
    y_treatment: np.ndarray,
    y_control: np.ndarray,
    centering: str,
) -> tuple[np.ndarray, np.ndarray]:
    mean_t = float(np.mean(y_treatment))
    mean_c = float(np.mean(y_control))
    common_mean = float((np.sum(y_treatment) + np.sum(y_control)) / (y_treatment.size + y_control.size))
    if centering == "additive":
        return y_treatment - mean_t + common_mean, y_control - mean_c + common_mean
    if mean_t <= 0.0 or mean_c <= 0.0:
        raise ValueError("Multiplicative centering requires positive treatment and control means.")
    return y_treatment * (common_mean / mean_t), y_control * (common_mean / mean_c)


def _center_covariate_baseline(
    pre_treatment: np.ndarray,
    pre_control: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(pre_treatment).all() or not np.isfinite(pre_control).all():
        raise ValueError("CUPED power planning requires finite pre-period values for all units.")
    mean_t = float(np.mean(pre_treatment))
    mean_c = float(np.mean(pre_control))
    common_mean = float((np.sum(pre_treatment) + np.sum(pre_control)) / (pre_treatment.size + pre_control.size))
    return pre_treatment - mean_t + common_mean, pre_control - mean_c + common_mean


def _normalize_ibis_units(
    table: Any,
    *,
    unit_col: str,
    treatment_col: str,
    outcome_col: str,
    control_value: Any,
    treatment_value: Any,
    covariate_col: str | None,
) -> Any:
    required = [unit_col, treatment_col, outcome_col]
    if covariate_col is not None:
        required.append(covariate_col)
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"Input Ibis relation is missing required columns: {', '.join(missing)}.")

    if covariate_col is None:
        import ibis

        pre_value = ibis.null().cast("float64").name(PRE_VALUE)
    else:
        pre_value = table[covariate_col].cast("float64").name(PRE_VALUE)
    filtered = table.filter(table[treatment_col].isin([control_value, treatment_value]))
    return filtered.select(
        table[unit_col].name(UNIT_ID),
        table[treatment_col].name(VARIANT),
        (table[treatment_col] == treatment_value).name(IS_TREATMENT),
        pre_value,
        table[outcome_col].cast("float64").name(POST_VALUE),
    )


def _is_ibis_table(data: Any) -> bool:
    try:
        from ibis.expr.types import Table
    except ImportError:
        return False
    return isinstance(data, Table)


def _collect_query(query: Any) -> pl.DataFrame:
    try:
        native = query.to_polars()
    except Exception:
        try:
            native = query.execute()
        except Exception as error:
            raise RuntimeError("Could not collect the Ibis query into local unit-level data.") from error
    if isinstance(native, pl.DataFrame):
        return native
    try:
        return pl.from_dataframe(native)
    except Exception:
        return pl.DataFrame(native)
