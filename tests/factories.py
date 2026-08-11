"""Deterministic test data factories."""

from __future__ import annotations

import numpy as np
import polars as pl

from kinkajou import Experiment


def unit_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "pre_value": [10.0, 20.0, 8.0, 12.0],
            "post_value": [11.0, 20.5, 9.0, 13.5],
            "variant": ["control", "control", "treatment", "treatment"],
        }
    )


def make_experiment(df: object | None = None, *, covariates: list[str] | None = None) -> Experiment:
    return Experiment.from_units(
        unit_frame() if df is None else df,
        unit_col="customer_id",
        treatment_col="variant",
        outcome_col="post_value",
        covariates=["pre_value"] if covariates is None else covariates,
        control_value="control",
        treatment_value="treatment",
    )


def synthetic_power_frame(seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 80
    customer_id = np.arange(n * 2)
    variants = np.array(["control"] * n + ["treatment"] * n)
    pre = rng.gamma(shape=5.0, scale=2.0, size=n * 2)
    post = pre + rng.normal(0.0, 1.0, size=n * 2)
    return pl.DataFrame(
        {
            "customer_id": customer_id,
            "pre_value": pre,
            "post_value": post,
            "variant": variants,
        }
    )
