from __future__ import annotations

import numpy as np
import pytest

from mc_engine.analytics import black_scholes_price
from mc_engine.models import EuropeanOption, GBMParameters
from mc_engine.pricing import price_european

PARAMETERS = GBMParameters(
    spot=100.0,
    rate=0.05,
    dividend_yield=0.01,
    volatility=0.2,
    maturity=1.0,
)
CALL = EuropeanOption(strike=100.0, option_type="call")


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_agrees_with_black_scholes_statistically(option_type: str) -> None:
    option = EuropeanOption(strike=100.0, option_type=option_type)
    result = price_european(
        PARAMETERS,
        option,
        simulations=300_000,
        rng=np.random.default_rng(123),
    )
    analytical = black_scholes_price(PARAMETERS, option)
    assert abs(result.price - analytical) < 4.0 * result.standard_error
    assert result.confidence_low < result.price < result.confidence_high


def test_pricing_is_reproducible_across_batch_sizes() -> None:
    first = price_european(
        PARAMETERS,
        CALL,
        simulations=20_000,
        rng=np.random.default_rng(19),
        batch_size=20_000,
    )
    second = price_european(
        PARAMETERS,
        CALL,
        simulations=20_000,
        rng=np.random.default_rng(19),
        batch_size=777,
    )
    assert second.price == pytest.approx(first.price, rel=1e-14)
    assert second.standard_error == pytest.approx(first.standard_error, rel=1e-14)


def test_antithetic_pairs_are_counted_as_independent_samples() -> None:
    result = price_european(
        PARAMETERS,
        CALL,
        simulations=10_000,
        rng=np.random.default_rng(5),
        antithetic=True,
    )
    assert result.simulated_paths == 10_000
    assert result.effective_samples == 5_000
    assert result.variance_reduction == "antithetic"


def test_control_variate_reduces_standard_error_for_at_the_money_call() -> None:
    baseline = price_european(
        PARAMETERS,
        CALL,
        simulations=100_000,
        rng=np.random.default_rng(31),
    )
    controlled = price_european(
        PARAMETERS,
        CALL,
        simulations=100_000,
        rng=np.random.default_rng(31),
        control_variate=True,
    )
    assert controlled.standard_error < baseline.standard_error
    assert controlled.control_coefficient is not None


def test_combined_variance_reduction_agrees_with_analytical_price() -> None:
    result = price_european(
        PARAMETERS,
        CALL,
        simulations=100_000,
        rng=np.random.default_rng(47),
        antithetic=True,
        control_variate=True,
        batch_size=10_000,
    )
    analytical = black_scholes_price(PARAMETERS, CALL)
    assert abs(result.price - analytical) < 4.0 * result.standard_error
    assert result.variance_reduction == "antithetic+control_variate"


def test_odd_antithetic_path_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        price_european(
            PARAMETERS,
            CALL,
            simulations=101,
            rng=np.random.default_rng(1),
            antithetic=True,
        )


def test_too_few_independent_samples_are_rejected() -> None:
    with pytest.raises(ValueError, match="two independent"):
        price_european(
            PARAMETERS,
            CALL,
            simulations=1,
            rng=np.random.default_rng(1),
        )
