# kinkajou

A Python package for frequentist analysis and power planning for randomized customer-level experiments with skewed business metrics.

```python
import polars as pl
from kinkajou import Cuped, Experiment, Winsorization

df = pl.DataFrame(
    {
        "customer_id": [1, 2, 3, 4],
        "pre_value": [10.0, 20.0, 8.0, 12.0],
        "post_value": [11.0, 20.5, 9.0, 13.5],
        "variant": ["control", "control", "treatment", "treatment"],
    }
)

exp = Experiment.from_units(
    df,
    unit_col="customer_id",
    treatment_col="variant",
    outcome_col="post_value",
    covariate_col="pre_value",
    control_value="control",
    treatment_value="treatment",
)

result = exp.analyze(
    adjustment=[Winsorization(lower=0.0, upper=0.01), Cuped()],
    inference="bootstrap",
    n_resamples=999,
    seed=42,
)
print(result.summary())
```

## Features

* Object-based API centered on `Experiment`
* A clear one-row-per-unit input contract
* Narwhals-compatible local input normalized to Polars and lazy custom Ibis unit relations
* Composable winsorization and weighted CUPED adjustments
* Local bootstrap confidence intervals for absolute and relative effects
* Studentized permutation p-values
* Simulation-based power planning that reuses the final-analysis machinery
* Tidy result objects with Polars and pandas output helpers

## Development

```bash
uv sync
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run ty check .
```

Documentation is built with Zensical:

```bash
just docs-serve
just docs-build
```

See the [changelog](CHANGELOG.md) for notable changes.
