# Monte Carlo Option-Pricing Engine

A Python implementation for pricing European calls and puts under risk-neutral geometric Brownian motion. It reports the price estimate, standard error, and confidence interval alongside the Black–Scholes value.

## See it run

![Terminal output of mc-engine demo and the variance-reduction benchmark](docs/images/demo-cli.png)

1. **Monte Carlo price:** the estimate for an at-the-money European call (S0=100, K=100, sigma=0.2, T=1) from 200,000 paths.
2. **Confidence interval:** the 95% interval built from the standard error and the effective sample count.
3. **Black-Scholes check:** the closed-form price, which falls inside the interval.
4. **Variance reduction:** the demo pairs antithetic draws and uses a control variate.
5. **Benchmark:** at 1,000,000 paths each, antithetic plus control variate cuts the standard error from about 0.0147 to 0.0027, at a higher cost per path.

![Pricing diagnostics plot written by mc-engine demo](docs/images/pricing-diagnostics.png)

1. **Terminal prices:** the simulated distribution of the stock price at expiry, with the strike marked.
2. **Discounted payoffs:** most paths finish out of the money and pay zero; the rest form the right tail.
3. **Convergence:** the running price settles onto the Black-Scholes value as paths increase (log scale).

Reproduce with `mc-engine demo` (writes `outputs/demo/pricing_diagnostics.png`) and `python examples/benchmark.py`. Timings vary by machine.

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
