from __future__ import annotations

import numpy as np
import pytest

from mc_engine.payoffs import european_payoff


def test_call_payoff() -> None:
    result = european_payoff(np.array([80.0, 100.0, 125.0]), 100.0, "call")
    np.testing.assert_array_equal(result, np.array([0.0, 0.0, 25.0]))


def test_put_payoff() -> None:
    result = european_payoff(np.array([80.0, 100.0, 125.0]), 100.0, "put")
    np.testing.assert_array_equal(result, np.array([20.0, 0.0, 0.0]))


def test_invalid_terminal_prices_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        european_payoff(np.array([100.0, np.nan]), 100.0, "call")
