from __future__ import annotations

import math

import pytest

from mc_engine.analytics import black_scholes_price
from mc_engine.models import EuropeanOption, GBMParameters


def test_known_black_scholes_at_the_money_prices() -> None:
    parameters = GBMParameters(spot=100.0, rate=0.05, volatility=0.2, maturity=1.0)
    call = black_scholes_price(parameters, EuropeanOption(100.0, "call"))
    put = black_scholes_price(parameters, EuropeanOption(100.0, "put"))
    assert call == pytest.approx(10.450583572185565)
    assert put == pytest.approx(5.573526022256971)


def test_put_call_parity_with_dividends() -> None:
    parameters = GBMParameters(
        spot=112.0,
        rate=0.04,
        dividend_yield=0.015,
        volatility=0.31,
        maturity=2.5,
    )
    call = black_scholes_price(parameters, EuropeanOption(105.0, "call"))
    put = black_scholes_price(parameters, EuropeanOption(105.0, "put"))
    parity = 112.0 * math.exp(-0.015 * 2.5) - 105.0 * math.exp(-0.04 * 2.5)
    assert call - put == pytest.approx(parity)


def test_zero_maturity_returns_intrinsic_value() -> None:
    parameters = GBMParameters(spot=90.0, rate=0.05, volatility=0.2, maturity=0.0)
    assert black_scholes_price(parameters, EuropeanOption(100.0, "put")) == 10.0
    assert black_scholes_price(parameters, EuropeanOption(100.0, "call")) == 0.0


def test_zero_volatility_uses_discounted_deterministic_payoff() -> None:
    parameters = GBMParameters(spot=100.0, rate=0.05, volatility=0.0, maturity=1.0)
    expected = math.exp(-0.05) * (100.0 * math.exp(0.05) - 100.0)
    assert black_scholes_price(parameters, EuropeanOption(100.0, "call")) == pytest.approx(expected)
