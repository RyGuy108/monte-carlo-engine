"""Risk-neutral geometric Brownian motion simulation."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from mc_engine.models import GBMParameters


def _validate_simulation_count(simulations: int) -> None:
    if isinstance(simulations, bool) or not isinstance(simulations, int):
        raise TypeError("simulations must be an integer")
    if simulations <= 0:
        raise ValueError("simulations must be positive")


def terminal_prices_from_shocks(
    parameters: GBMParameters,
    shocks: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Transform standard-normal shocks into terminal GBM prices."""

    standard_normals = np.asarray(shocks, dtype=np.float64)
    if standard_normals.ndim != 1:
        raise ValueError("shocks must be a one-dimensional array")
    if not np.all(np.isfinite(standard_normals)):
        raise ValueError("shocks must contain only finite values")

    drift = (
        parameters.rate - parameters.dividend_yield - 0.5 * parameters.volatility**2
    ) * parameters.maturity
    diffusion = parameters.volatility * math.sqrt(parameters.maturity)
    try:
        with np.errstate(over="raise", invalid="raise"):
            prices = parameters.spot * np.exp(drift + diffusion * standard_normals)
    except FloatingPointError as exc:
        raise FloatingPointError(
            "GBM parameters produced non-finite terminal prices; check the time horizon "
            "and volatility"
        ) from exc
    return np.asarray(prices, dtype=np.float64)


def simulate_gbm_terminal(
    *,
    spot: float,
    rate: float,
    dividend_yield: float,
    volatility: float,
    maturity: float,
    simulations: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Simulate terminal asset prices under risk-neutral GBM.

    Randomness is explicit: callers own and inject the NumPy generator. This
    makes independent streams and deterministic tests straightforward.
    """

    _validate_simulation_count(simulations)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    parameters = GBMParameters(
        spot=spot,
        rate=rate,
        dividend_yield=dividend_yield,
        volatility=volatility,
        maturity=maturity,
    )
    if parameters.maturity == 0.0 or parameters.volatility == 0.0:
        deterministic_terminal = parameters.spot * math.exp(
            (parameters.rate - parameters.dividend_yield) * parameters.maturity
        )
        return np.full(simulations, deterministic_terminal, dtype=np.float64)

    return terminal_prices_from_shocks(parameters, rng.standard_normal(simulations))
