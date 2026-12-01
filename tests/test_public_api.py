"""Tests for the public package surface."""

from dataclasses import FrozenInstanceError
from importlib.resources import files

import pytest

from kinkajou import (
    AdjustmentCoefficient,
    AdjustmentComparisonResult,
    AnalysisResult,
    Cuped,
    Experiment,
    PowerResult,
    Winsorization,
)


def test_public_imports() -> None:
    import kinkajou

    assert kinkajou.Experiment is Experiment
    assert kinkajou.Cuped is Cuped
    assert kinkajou.Winsorization is Winsorization
    assert kinkajou.AdjustmentCoefficient is AdjustmentCoefficient
    assert kinkajou.AdjustmentComparisonResult is AdjustmentComparisonResult
    assert kinkajou.AnalysisResult is AnalysisResult
    assert kinkajou.PowerResult is PowerResult
    assert set(kinkajou.__all__) == {
        "AdjustmentCoefficient",
        "AdjustmentComparisonResult",
        "AnalysisResult",
        "Cuped",
        "Experiment",
        "PowerResult",
        "Winsorization",
    }
    assert not hasattr(kinkajou, "_RegressionAdjustment")
    assert not hasattr(kinkajou, "MetricSpec")


def test_public_records_are_frozen_and_package_is_typed() -> None:
    winsorization = Winsorization(0.01)
    coefficient = AdjustmentCoefficient("cuped", "pre_value", "common", 1.0)

    with pytest.raises(FrozenInstanceError):
        setattr(winsorization, "lower", 0.02)  # noqa: B010
    with pytest.raises(FrozenInstanceError):
        setattr(coefficient, "value", 2.0)  # noqa: B010

    assert files("kinkajou").joinpath("py.typed").is_file()
