"""DuckDB-backed tests for lazy Ibis execution."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from kinkajou import Cuped, Experiment


def test_from_units_keeps_custom_ibis_query_lazy_until_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    import ibis

    import kinkajou.experiment as experiment_module

    con = ibis.duckdb.connect()
    events_df = pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "event_ts": [
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
                "2026-01-10",
                "2026-02-10",
            ],
            "revenue": [10.0, 11.0, 20.0, 20.5, 8.0, 9.0, 12.0, 13.5],
        }
    )
    assignments_df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "variant": ["control", "control", "treatment", "treatment"],
        }
    )
    events = con.create_table("events_test", events_df)
    assignments = con.create_table("assignments_test", assignments_df)

    pre_events = events.filter((events.event_ts >= "2026-01-01") & (events.event_ts < "2026-02-01"))
    pre = pre_events.group_by("customer_id").aggregate(
        pre_value=pre_events.revenue.sum(),
        pre_orders=pre_events.revenue.count(),
    )
    post_events = events.filter((events.event_ts >= "2026-02-01") & (events.event_ts < "2026-03-01"))
    post = post_events.group_by("customer_id").aggregate(post_value=post_events.revenue.sum())
    assigned_pre = assignments.left_join(pre, "customer_id")
    units = assigned_pre.left_join(post, "customer_id").select(
        assigned_pre.customer_id,
        assigned_pre.variant,
        assigned_pre.pre_value,
        assigned_pre.pre_orders,
        post.post_value,
    )

    exp = Experiment.from_units(
        units,
        unit_col="customer_id",
        treatment_col="variant",
        outcome_col="post_value",
        covariates=["pre_value", "pre_orders"],
        control_value="control",
        treatment_value="treatment",
    )

    assert exp.data is None
    assert "SELECT" in exp.sql().upper()
    assert "SUM" in exp.sql().upper()
    exp.materialize("normalized_units_test")
    with pytest.raises(RuntimeError, match="Could not materialize"):
        exp.materialize("normalized_units_test")
    exp.materialize("normalized_units_test", overwrite=True)
    assert exp.collect().sort("unit_id").select("pre_value", "pre_orders", "post_value").to_dict(as_series=False) == {
        "pre_value": [10.0, 20.0, 8.0, 12.0],
        "pre_orders": [1.0, 1.0, 1.0, 1.0],
        "post_value": [11.0, 20.5, 9.0, 13.5],
    }

    original_collect = experiment_module._collect_query
    collection_count = 0

    def counting_collect(query: object) -> pl.DataFrame:
        nonlocal collection_count
        collection_count += 1
        return original_collect(query)

    monkeypatch.setattr(experiment_module, "_collect_query", counting_collect)
    exp.compare_adjustments(adjustments=(None, Cuped(["pre_value", "pre_orders"])), n_resamples=40, seed=4)

    assert collection_count == 1
