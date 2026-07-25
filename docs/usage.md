# Usage

Kinkajou expects one row per independently randomized experimental unit. The
outcome must be present; the pre-experiment covariate is optional unless CUPED
adjustment is requested. Cluster-randomized data must currently be aggregated
to one row per randomization cluster before analysis.

```python
import polars as pl

from kinkajou import Cuped, Experiment, Winsorization

units = pl.DataFrame(
    {
        "customer_id": [1, 2, 3, 4],
        "variant": ["control", "control", "treatment", "treatment"],
        "pre_revenue": [10.0, 20.0, 8.0, 12.0],
        "post_revenue": [11.0, 20.5, 9.0, 13.5],
    }
)

experiment = Experiment.from_units(
    units,
    unit_col="customer_id",
    treatment_col="variant",
    outcome_col="post_revenue",
    covariate_col="pre_revenue",
    control_value="control",
    treatment_value="treatment",
)

result = experiment.analyze(
    adjustment=[Winsorization(lower=0.0, upper=0.01), Cuped()],
    inference="bootstrap",
    n_resamples=9_999,
    seed=42,
)

print(result.absolute_effect, result.absolute_ci_low, result.absolute_ci_high)
print(result.relative_effect, result.relative_ci_low, result.relative_ci_high)
```

`from_units` also accepts an Ibis table expression with the same logical
columns. The expression remains lazy, so custom metric aggregation, filtering,
and joins stay in the Ibis query until `collect()`, `unit_data()`, or local
analysis is requested.

Eager dataframe inputs supported by Narwhals, including pandas and PyArrow,
are converted to Polars internally. Polars `LazyFrame` inputs are collected;
use an Ibis relation when query pushdown must be retained.

Adjustment lists are applied in order. CUPED changes the final estimator and
must therefore be the final adjustment:

```python
adjustments = [
    Winsorization(lower=0.0, upper=0.01),
    Cuped(),
]
```

See [Statistical methods](statistics.md) for the precise effect definitions,
resampling behavior, CUPED coefficient, and power-planning baselines.
