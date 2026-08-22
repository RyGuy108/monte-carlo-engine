"""Command-line interface for reproducible pricing experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from mc_engine.analytics import black_scholes_price
from mc_engine.models import EuropeanOption, GBMParameters
from mc_engine.pricing import price_european
from mc_engine.simulation import simulate_gbm_terminal
from mc_engine.visualization import plot_pricing_diagnostics


def _add_pricing_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spot", type=float, default=100.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--dividend-yield", type=float, default=0.0)
    parser.add_argument("--volatility", type=float, default=0.2)
    parser.add_argument("--maturity", type=float, default=1.0)
    parser.add_argument("--type", choices=("call", "put"), default="call")
    parser.add_argument("--simulations", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--antithetic", action="store_true")
    parser.add_argument("--control-variate", action="store_true")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--plot-simulations", type=int, default=50_000)
    parser.add_argument("--json", action="store_true", dest="as_json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mc-engine",
        description="Price European options with validated Monte Carlo simulation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_parser = subparsers.add_parser("price", help="run a pricing experiment")
    _add_pricing_arguments(price_parser)

    demo_parser = subparsers.add_parser("demo", help="run the documented example")
    demo_parser.set_defaults(
        spot=100.0,
        strike=100.0,
        rate=0.05,
        dividend_yield=0.0,
        volatility=0.2,
        maturity=1.0,
        type="call",
        simulations=200_000,
        batch_size=100_000,
        seed=7,
        confidence_level=0.95,
        antithetic=True,
        control_variate=True,
        plot=Path("outputs/demo/pricing_diagnostics.png"),
        plot_simulations=50_000,
        as_json=False,
    )
    return parser


def _result_payload(args: argparse.Namespace) -> dict[str, Any]:
    parameters = GBMParameters(
        spot=args.spot,
        rate=args.rate,
        dividend_yield=args.dividend_yield,
        volatility=args.volatility,
        maturity=args.maturity,
    )
    option = EuropeanOption(strike=args.strike, option_type=args.type)

    price_seed, plot_seed = np.random.SeedSequence(args.seed).spawn(2)
    result = price_european(
        parameters,
        option,
        simulations=args.simulations,
        rng=np.random.default_rng(price_seed),
        confidence_level=args.confidence_level,
        batch_size=args.batch_size,
        antithetic=args.antithetic,
        control_variate=args.control_variate,
    )
    analytical_price = black_scholes_price(parameters, option)

    plot_path: str | None = None
    if args.plot is not None:
        terminal_prices = simulate_gbm_terminal(
            spot=parameters.spot,
            rate=parameters.rate,
            dividend_yield=parameters.dividend_yield,
            volatility=parameters.volatility,
            maturity=parameters.maturity,
            simulations=args.plot_simulations,
            rng=np.random.default_rng(plot_seed),
        )
        plot_path = str(plot_pricing_diagnostics(parameters, option, terminal_prices, args.plot))

    return {
        "monte_carlo_price": result.price,
        "standard_error": result.standard_error,
        "confidence_level": result.confidence_level,
        "confidence_low": result.confidence_low,
        "confidence_high": result.confidence_high,
        "black_scholes_price": analytical_price,
        "absolute_error": abs(result.price - analytical_price),
        "simulated_paths": result.simulated_paths,
        "effective_samples": result.effective_samples,
        "variance_reduction": result.variance_reduction,
        "control_coefficient": result.control_coefficient,
        "seed": args.seed,
        "plot": plot_path,
    }


def _print_human_readable(payload: dict[str, Any]) -> None:
    confidence_percent = 100.0 * payload["confidence_level"]
    print(f"Monte Carlo price : {payload['monte_carlo_price']:.6f}")
    print(f"Standard error    : {payload['standard_error']:.6f}")
    print(
        f"{confidence_percent:g}% confidence : "
        f"[{payload['confidence_low']:.6f}, {payload['confidence_high']:.6f}]"
    )
    print(f"Black--Scholes    : {payload['black_scholes_price']:.6f}")
    print(f"Absolute error    : {payload['absolute_error']:.6f}")
    print(f"Simulated paths   : {payload['simulated_paths']:,}")
    print(f"Effective samples : {payload['effective_samples']:,}")
    print(f"Variance reduction: {payload['variance_reduction']}")
    if payload["plot"] is not None:
        print(f"Diagnostics       : {payload['plot']}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = _result_payload(args)
    except (TypeError, ValueError, FloatingPointError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_human_readable(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
