from __future__ import annotations

import math

import numpy as np
import pytest

from mc_engine.simulation import simulate_gbm_terminal


def _simulate(seed: int, simulations: int = 10_000) -> np.ndarray:
    return simulate_gbm_terminal(
        spot=100.0,
        rate=0.05,
        dividend_yield=0.02,
        volatility=0.2,
        maturity=1.0,
        simulations=simulations,
        rng=np.random.default_rng(seed),
    )


def test_simulation_is_reproducible_without_global_state() -> None:
    np.testing.assert_array_equal(_simulate(42), _simulate(42))
    assert not np.array_equal(_simulate(42), _simulate(43))


def test_terminal_mean_matches_risk_neutral_expectation() -> None:
    prices = _simulate(11, simulations=300_000)
    expected = 100.0 * math.exp((0.05 - 0.02) * 1.0)
    sample_standard_error = float(np.std(prices, ddof=1) / math.sqrt(prices.size))
    assert abs(float(np.mean(prices)) - expected) < 4.0 * sample_standard_error


def test_zero_volatility_is_deterministic_and_does_not_consume_rng() -> None:
    rng = np.random.default_rng(7)
    expected_next_draw = np.random.default_rng(7).standard_normal()
    prices = simulate_gbm_terminal(
        spot=100.0,
        rate=0.05,
        dividend_yield=0.01,
        volatility=0.0,
        maturity=2.0,
        simulations=5,
        rng=rng,
    )
    np.testing.assert_allclose(prices, 100.0 * math.exp(0.08))
    assert rng.standard_normal() == expected_next_draw


@pytest.mark.parametrize("simulations", [0, -1])
def test_invalid_simulation_count_is_rejected(simulations: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        _simulate(1, simulations=simulations)


def test_non_integer_simulation_count_is_rejected() -> None:
    with pytest.raises(TypeError, match="integer"):
        _simulate(1, simulations=10.5)  # type: ignore[arg-type]
