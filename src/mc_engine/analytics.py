"""Closed-form prices used as an independent correctness oracle."""

from __future__ import annotations

import math
from statistics import NormalDist

from mc_engine.models import EuropeanOption, GBMParameters, OptionType

_STANDARD_NORMAL = NormalDist()


def black_scholes_price(parameters: GBMParameters, option: EuropeanOption) -> float:
    """Return the Black--Scholes price with continuous dividend yield."""

    spot = parameters.spot
    strike = option.strike
    maturity = parameters.maturity
    rate = parameters.rate
    dividend_yield = parameters.dividend_yield
    volatility = parameters.volatility

    if maturity == 0.0:
        if option.option_type is OptionType.CALL:
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)

    discount = math.exp(-rate * maturity)
    if volatility == 0.0:
        terminal = spot * math.exp((rate - dividend_yield) * maturity)
        if option.option_type is OptionType.CALL:
            return discount * max(terminal - strike, 0.0)
        return discount * max(strike - terminal, 0.0)

    scaled_volatility = volatility * math.sqrt(maturity)
    d1 = (
        math.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * maturity
    ) / scaled_volatility
    d2 = d1 - scaled_volatility
    discounted_spot = spot * math.exp(-dividend_yield * maturity)
    discounted_strike = strike * discount

    if option.option_type is OptionType.CALL:
        return discounted_spot * _STANDARD_NORMAL.cdf(d1) - discounted_strike * (
            _STANDARD_NORMAL.cdf(d2)
        )
    return discounted_strike * _STANDARD_NORMAL.cdf(-d2) - discounted_spot * (
        _STANDARD_NORMAL.cdf(-d1)
    )
