"""Compare estimator precision and throughput without asserting performance."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from mc_engine import EuropeanOption, GBMParameters, black_scholes_price, price_european


def main() -> None:
    parameters = GBMParameters(spot=100.0, rate=0.05, volatility=0.2, maturity=1.0)
    option = EuropeanOption(strike=100.0, option_type="call")
    analytical = black_scholes_price(parameters, option)
    simulations = 1_000_000
    methods = [
        ("baseline", False, False),
        ("antithetic", True, False),
        ("control", False, True),
        ("antithetic+control", True, True),
    ]

    print(f"Black--Scholes reference: {analytical:.8f}")
    print(f"Paths per experiment: {simulations:,}\n")
    print(f"{'method':24} {'price':>11} {'std error':>12} {'ms':>10} {'paths/s':>14}")
    for name, antithetic, control in methods:
        started = perf_counter()
        result = price_european(
            parameters,
            option,
            simulations=simulations,
            rng=np.random.default_rng(17),
            antithetic=antithetic,
            control_variate=control,
        )
        elapsed = perf_counter() - started
        print(
            f"{name:24} {result.price:11.7f} {result.standard_error:12.7f} "
            f"{elapsed * 1_000:10.2f} {simulations / elapsed:14,.0f}"
        )


if __name__ == "__main__":
    main()
