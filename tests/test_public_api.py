"""Tests for the public package surface."""

from kinkajou import Cuped, Experiment, Winsorization


def test_public_imports() -> None:
    import kinkajou

    assert kinkajou.Experiment is Experiment
    assert kinkajou.Cuped is Cuped
    assert kinkajou.Winsorization is Winsorization
    assert not hasattr(kinkajou, "MetricSpec")
