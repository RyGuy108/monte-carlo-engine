# Monte Carlo Option-Pricing Engine

A Python implementation for pricing European calls and puts under risk-neutral geometric Brownian motion. It reports the price estimate, standard error, and confidence interval alongside the Black–Scholes value.

## How it works

The [simulation module](src/mc_engine/simulation.py) generates terminal prices directly because a European payoff only depends on the price at expiry. The [pricing module](src/mc_engine/pricing.py) processes samples in batches and combines running moments to bound memory use. It can pair antithetic draws and use a control variate to reduce variance. Confidence intervals account for the effective number of independent observations.

## Run locally

Use Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
mc-engine demo
```

The demo writes pricing diagnostics to `outputs/demo/pricing_diagnostics.png`. Run `mc-engine price --help` to set the market and simulation inputs, or `python examples/benchmark.py` to compare variance-reduction methods at equal path counts. Run `python -m pytest` for tests.
