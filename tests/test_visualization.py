from __future__ import annotations

from pathlib import Path

import numpy as np

from mc_engine.models import EuropeanOption, GBMParameters
from mc_engine.simulation import simulate_gbm_terminal
from mc_engine.visualization import plot_pricing_diagnostics


def test_diagnostic_plot_is_written(tmp_path: Path) -> None:
    parameters = GBMParameters(spot=100.0, rate=0.05, volatility=0.2, maturity=1.0)
    option = EuropeanOption(strike=100.0, option_type="call")
    terminal_prices = simulate_gbm_terminal(
        spot=parameters.spot,
        rate=parameters.rate,
        dividend_yield=parameters.dividend_yield,
        volatility=parameters.volatility,
        maturity=parameters.maturity,
        simulations=1_000,
        rng=np.random.default_rng(3),
    )
    output = plot_pricing_diagnostics(
        parameters,
        option,
        terminal_prices,
        tmp_path / "nested" / "diagnostics.png",
    )
    assert output.exists()
    assert output.stat().st_size > 10_000
