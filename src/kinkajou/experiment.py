"""Public Experiment API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from kinkajou.adjustments import (
    AdjustmentInput,
    Cuped,
    adjustment_names,
    apply_adjustments,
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
        return ExperimentData(_collect_query(self._query)).frame

    def materialize(self, table_name: str) -> Any:
        query = self.query()
        try:
            backend = query._find_backend()
        except Exception as error:
            raise RuntimeError("Could not identify the Ibis backend for materialization.") from error
        try:
            return backend.create_table(table_name, obj=query, overwrite=True)
        except Exception as error:
            raise RuntimeError(
                "This backend does not support materialization; use sql() or collect() instead."
            ) from error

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
        estimate = apply_adjustments(y_t, y_c, pre_t, pre_c, adjustments)
        absolute_ci_low: float | None = None
        absolute_ci_high: float | None = None
        relative_ci_low: float | None = None
        relative_ci_high: float | None = None
        effect_status = relative_status(estimate)
        invalid_relative_resamples = 0
        test_statistic: float | None = None
        p_value: float | None = None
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
            )
            absolute_ci_low = bootstrap.absolute_ci_low
            absolute_ci_high = bootstrap.absolute_ci_high
            relative_ci_low = bootstrap.relative_ci_low
            relative_ci_high = bootstrap.relative_ci_high
            invalid_relative_resamples = bootstrap.invalid_relative_resamples
            if effect_status == "ok":
                effect_status = bootstrap.relative_effect_status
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
            )
            p_value = permutation.p_value
            test_statistic = permutation.observed_statistic

        return AnalysisResult(
            adjustments=adjustment_names(adjustments),
            inference=inference,
            mean_control=estimate.mean_control,
            mean_treatment=estimate.mean_treatment,
            unadjusted_absolute_effect=estimate.unadjusted_absolute_effect,
            unadjusted_relative_effect=estimate.unadjusted_relative_effect,
            absolute_effect=estimate.absolute_effect,
            relative_effect=estimate.relative_effect,
            absolute_ci_low=absolute_ci_low,
            absolute_ci_high=absolute_ci_high,
            relative_ci_low=relative_ci_low,
            relative_ci_high=relative_ci_high,
            relative_effect_status=effect_status,
            invalid_relative_resamples=invalid_relative_resamples,
            test_statistic=test_statistic,
            p_value=p_value,
            cuped_theta=estimate.cuped_theta,
            winsorization_lower_fraction=estimate.winsorization_lower_fraction,
            winsorization_upper_fraction=estimate.winsorization_upper_fraction,
            winsorization_lower_value=estimate.winsorization_lower_value,
            winsorization_upper_value=estimate.winsorization_upper_value,
            alpha=alpha,
            n_resamples=n_resamples,
            n_treatment=data.n_treatment,
            n_control=data.n_control,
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
        results = [
            self.analyze(
                adjustment=adjustment,
                inference=inference,
                n_resamples=n_resamples,
                alpha=alpha,
                seed=seed,
            )
            for adjustment in adjustments
        ]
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
        if effect_mode == "relative" and target_effect < -1.0:
            raise ValueError("A relative target_effect must be greater than or equal to -1.")
        if baseline not in {"centered", "observed"}:
            raise ValueError("Invalid baseline. Expected 'centered' or 'observed'.")
        if centering not in {"additive", "multiplicative"}:
            raise ValueError("Invalid centering. Expected 'additive' or 'multiplicative'.")
        if n_simulations <= 0:
            raise ValueError("n_simulations must be positive.")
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

        if effect_mode == "relative":
            expected_treatment_mean = float(np.mean(base_t) * (1.0 + target_effect))
            expected_control_mean = float(np.mean(base_c))
            if expected_control_mean <= 0.0:
                raise ValueError("Relative power planning requires a positive control mean after centering.")
            planned_effect = (expected_treatment_mean - expected_control_mean) / expected_control_mean
        else:
            expected_treatment_mean = float(np.mean(base_t) + target_effect)
            expected_control_mean = float(np.mean(base_c))
            planned_effect = expected_treatment_mean - expected_control_mean

        rows: list[dict[str, Any]] = []
        for sample_size in sample_sizes:
            if sample_size <= 0:
                raise ValueError("sample_sizes must contain positive integers.")
            detections = 0
            for _ in range(n_simulations):
                sim_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                t_idx = rng.integers(0, base_t.size, size=sample_size)
                c_idx = rng.integers(0, base_c.size, size=sample_size)
                sim_t = base_t[t_idx].copy()
                sim_c = base_c[c_idx].copy()
                if effect_mode == "relative":
                    sim_t = sim_t * (1.0 + target_effect)
                else:
                    sim_t = sim_t + target_effect
                sim_frame = pl.DataFrame(
                    {
                        "unit_id": list(range(sample_size * 2)),
                        "variant": ["control"] * sample_size + ["treatment"] * sample_size,
                        "is_treatment": [False] * sample_size + [True] * sample_size,
                        "pre_value": np.concatenate([base_pre_c[c_idx], base_pre_t[t_idx]]),
                        "post_value": np.concatenate([sim_c, sim_t]),
                    }
                )
                sim_exp = Experiment(ExperimentData(sim_frame), metadata={"source": "power_simulation"})
                result = sim_exp.analyze(
                    adjustment=adjustment,
                    inference=inference,
                    n_resamples=n_resamples,
                    alpha=alpha,
                    seed=sim_seed,
                )
                if _detected(result, planned_effect, effect_mode):
                    detections += 1
            rows.append(
                {
                    "sample_size_per_group": sample_size,
                    "estimated_power": detections / n_simulations,
                    "n_simulations": n_simulations,
                    "n_resamples": n_resamples,
                    "target_effect": target_effect,
                    "effect_mode": effect_mode,
                    "effect_interpretation": effect_interpretation,
                    "simulated_total_effect": planned_effect,
                    "baseline": baseline,
                    "centering": resolved_centering,
                    "adjustments": list(adjustment_names(normalized_adjustments)),
                    "inference": inference,
                    "alpha": alpha,
                    "seed": seed,
                }
            )
        return PowerResult(rows)

    def _resolved_data(self) -> ExperimentData:
        if self.data is not None:
            return self.data
        return ExperimentData(self.collect())


def _detected(result: AnalysisResult, planned_effect: float, effect_mode: str) -> bool:
    if result.inference == "permutation":
        return result.p_value is not None and result.p_value < result.alpha
    if effect_mode == "relative":
        ci_low = result.relative_ci_low
        ci_high = result.relative_ci_high
    else:
        ci_low = result.absolute_ci_low
        ci_high = result.absolute_ci_high
    if ci_low is None or ci_high is None:
        return False
    if planned_effect >= 0:
        return ci_low > 0
    return ci_high < 0


def _validate_analysis_args(
    inference: str,
    n_resamples: int,
    alpha: float,
    alternative: str,
) -> None:
    if inference not in {"bootstrap", "permutation"}:
        raise ValueError("Invalid inference. Expected 'bootstrap' or 'permutation'.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("Invalid alternative. Expected 'two-sided', 'greater', or 'less'.")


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
