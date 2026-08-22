from __future__ import annotations

import math

import pytest

from mc_engine.models import EuropeanOption, GBMParameters, OptionType


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("spot", 0.0, "spot must be positive"),
        ("volatility", -0.1, "volatility must be non-negative"),
        ("maturity", -1.0, "maturity must be non-negative"),
        ("rate", math.inf, "rate must be finite"),
    ],
)
def test_gbm_parameters_reject_invalid_values(field: str, value: float, message: str) -> None:
    values = dict(spot=100.0, rate=0.05, volatility=0.2, maturity=1.0)
    values[field] = value
    with pytest.raises(ValueError, match=message):
        GBMParameters(**values)


def test_option_normalizes_type() -> None:
    option = EuropeanOption(strike=100.0, option_type="CALL")
    assert option.option_type is OptionType.CALL


@pytest.mark.parametrize("strike", [0.0, -1.0, math.nan])
def test_option_rejects_invalid_strike(strike: float) -> None:
    with pytest.raises(ValueError):
        EuropeanOption(strike=strike, option_type="call")


def test_option_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="call.*put"):
        EuropeanOption(strike=100.0, option_type="straddle")
