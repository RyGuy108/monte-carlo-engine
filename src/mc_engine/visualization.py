"""Diagnostic plots for distributions and estimator convergence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt

from mc_engine.analytics import black_scholes_price
from mc_engine.models import EuropeanOption, GBMParameters
from mc_engine.payoffs import european_payoff


def plot_pricing_diagnostics(
    parameters: GBMParameters,
    option: EuropeanOption,
    terminal_prices: npt.ArrayLike,
    output_path: str | Path,
) -> Path:
    """Plot terminal prices, discounted payoffs, and running-price convergence."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prices = np.asarray(terminal_prices, dtype=np.float64)
    if prices.ndim != 1 or prices.size < 2:
        raise ValueError("terminal_prices must be one-dimensional with at least two values")
    if not np.all(np.isfinite(prices)) or np.any(prices < 0.0):
        raise ValueError("terminal_prices must be finite and non-negative")

    discount = math.exp(-parameters.rate * parameters.maturity)
    discounted_payoffs = discount * european_payoff(
        prices,
        option.strike,
        option.option_type,
    )
    running_price = np.cumsum(discounted_payoffs) / np.arange(1, prices.size + 1)
    analytical_price = black_scholes_price(parameters, option)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(prices, bins=60, color="#2563eb", alpha=0.85)
    axes[0].axvline(option.strike, color="#dc2626", linestyle="--", label="Strike")
    axes[0].set(title="Terminal price distribution", xlabel="Terminal price", ylabel="Count")
    axes[0].legend()

    axes[1].hist(discounted_payoffs, bins=60, color="#059669", alpha=0.85)
    axes[1].set(
        title="Discounted payoff distribution",
        xlabel="Present value payoff",
        ylabel="Count",
    )

    axes[2].plot(np.arange(1, prices.size + 1), running_price, color="#7c3aed")
    axes[2].axhline(
        analytical_price,
        color="#dc2626",
        linestyle="--",
        label=f"Black--Scholes: {analytical_price:.4f}",
    )
    axes[2].set(
        title="Monte Carlo convergence",
        xlabel="Simulated paths",
        ylabel="Running price",
        xscale="log",
    )
    axes[2].legend()

    figure.suptitle(
        f"European {option.option_type.value}: S0={parameters.spot:g}, K={option.strike:g}, "
        f"sigma={parameters.volatility:g}, T={parameters.maturity:g}"
    )
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination
