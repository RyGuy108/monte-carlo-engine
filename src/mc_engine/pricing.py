"""Memory-bounded Monte Carlo estimators for European options."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from mc_engine.models import EuropeanOption, GBMParameters, MonteCarloResult
from mc_engine.payoffs import european_payoff
from mc_engine.simulation import terminal_prices_from_shocks


@dataclass(slots=True)
class _BivariateMoments:
    """Mergeable sample moments for payoff and optional control variable."""

    count: int = 0
    mean_y: float = 0.0
    mean_x: float = 0.0
    m2_y: float = 0.0
    m2_x: float = 0.0
    co_moment: float = 0.0

    def update(
        self,
        values_y: npt.NDArray[np.float64],
        values_x: npt.NDArray[np.float64] | None = None,
    ) -> None:
        batch_count = values_y.size
        if batch_count == 0:
            return

        batch_mean_y = float(np.mean(values_y))
        centered_y = values_y - batch_mean_y
        batch_m2_y = float(centered_y @ centered_y)

        if values_x is None:
            batch_mean_x = 0.0
            batch_m2_x = 0.0
            batch_co_moment = 0.0
        else:
            batch_mean_x = float(np.mean(values_x))
            centered_x = values_x - batch_mean_x
            batch_m2_x = float(centered_x @ centered_x)
            batch_co_moment = float(centered_x @ centered_y)

        if self.count == 0:
            self.count = batch_count
            self.mean_y = batch_mean_y
            self.mean_x = batch_mean_x
            self.m2_y = batch_m2_y
            self.m2_x = batch_m2_x
            self.co_moment = batch_co_moment
            return

        combined_count = self.count + batch_count
        weight = self.count * batch_count / combined_count
        delta_y = batch_mean_y - self.mean_y
        delta_x = batch_mean_x - self.mean_x

        self.m2_y += batch_m2_y + delta_y**2 * weight
        self.m2_x += batch_m2_x + delta_x**2 * weight
        self.co_moment += batch_co_moment + delta_x * delta_y * weight
        self.mean_y += delta_y * batch_count / combined_count
        self.mean_x += delta_x * batch_count / combined_count
        self.count = combined_count


def _require_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def price_european(
    parameters: GBMParameters,
    option: EuropeanOption,
    *,
    simulations: int,
    rng: np.random.Generator,
    confidence_level: float = 0.95,
    batch_size: int = 100_000,
    antithetic: bool = False,
    control_variate: bool = False,
) -> MonteCarloResult:
    """Estimate a European option price and its sampling uncertainty.

    ``batch_size`` bounds temporary memory. With antithetic variates, each
    ``(Z, -Z)`` pair is treated as one independent statistical observation;
    this is necessary for a valid standard error.
    """

    _require_positive_integer("simulations", simulations)
    _require_positive_integer("batch_size", batch_size)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 < confidence_level < 1.0 or not math.isfinite(confidence_level):
        raise ValueError("confidence_level must be finite and between zero and one")
    if antithetic and simulations % 2 != 0:
        raise ValueError("simulations must be even when antithetic variates are enabled")

    effective_samples = simulations // 2 if antithetic else simulations
    if effective_samples < 2:
        raise ValueError("at least two independent samples are required")

    units_per_batch = max(1, batch_size // 2) if antithetic else batch_size
    discount = math.exp(-parameters.rate * parameters.maturity)
    moments = _BivariateMoments()
    remaining = effective_samples

    while remaining:
        current = min(remaining, units_per_batch)
        shocks = rng.standard_normal(current)
        terminal_positive = terminal_prices_from_shocks(parameters, shocks)
        payoff_positive = european_payoff(
            terminal_positive,
            option.strike,
            option.option_type,
        )

        if antithetic:
            terminal_negative = terminal_prices_from_shocks(parameters, -shocks)
            payoff_negative = european_payoff(
                terminal_negative,
                option.strike,
                option.option_type,
            )
            discounted_payoff = discount * 0.5 * (payoff_positive + payoff_negative)
            discounted_terminal = discount * 0.5 * (terminal_positive + terminal_negative)
        else:
            discounted_payoff = discount * payoff_positive
            discounted_terminal = discount * terminal_positive

        moments.update(
            discounted_payoff,
            discounted_terminal if control_variate else None,
        )
        remaining -= current

    control_coefficient: float | None = None
    estimate = moments.mean_y
    residual_m2 = moments.m2_y
    if control_variate:
        if moments.m2_x > np.finfo(np.float64).eps:
            control_coefficient = moments.co_moment / moments.m2_x
        else:
            control_coefficient = 0.0
        expected_discounted_terminal = parameters.spot * math.exp(
            -parameters.dividend_yield * parameters.maturity
        )
        estimate -= control_coefficient * (moments.mean_x - expected_discounted_terminal)
        residual_m2 = (
            moments.m2_y
            + control_coefficient**2 * moments.m2_x
            - 2.0 * control_coefficient * moments.co_moment
        )

    sample_variance = max(residual_m2, 0.0) / (moments.count - 1)
    standard_error = math.sqrt(sample_variance / moments.count)
    critical_value = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    half_width = critical_value * standard_error

    methods: list[str] = []
    if antithetic:
        methods.append("antithetic")
    if control_variate:
        methods.append("control_variate")

    return MonteCarloResult(
        price=estimate,
        standard_error=standard_error,
        confidence_level=confidence_level,
        confidence_low=estimate - half_width,
        confidence_high=estimate + half_width,
        simulated_paths=simulations,
        effective_samples=effective_samples,
        variance_reduction="+".join(methods) if methods else "none",
        control_coefficient=control_coefficient,
    )
