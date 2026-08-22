"""Vectorized financial payoff functions."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from mc_engine.models import OptionType


def european_payoff(
    terminal_prices: npt.ArrayLike,
    strike: float,
    option_type: OptionType | str,
) -> npt.NDArray[np.float64]:
    """Return undiscounted European call or put payoffs."""

    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and positive")
    prices = np.asarray(terminal_prices, dtype=np.float64)
    if prices.ndim != 1:
        raise ValueError("terminal_prices must be a one-dimensional array")
    if not np.all(np.isfinite(prices)) or np.any(prices < 0.0):
        raise ValueError("terminal_prices must be finite and non-negative")

    kind = OptionType.parse(option_type)
    if kind is OptionType.CALL:
        return np.maximum(prices - strike, 0.0)
    return np.maximum(strike - prices, 0.0)
