# Monte Carlo Option-Pricing Engine

A reproducible, memory-bounded Python engine for pricing European options under
risk-neutral geometric Brownian motion. It reports confidence intervals,
validates estimates against Black--Scholes, supports antithetic and control
variates, and plots payoff distributions and estimator convergence.

## Quick start

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
mc-engine demo
```

The demo prices an at-the-money call with 200,000 paths and writes
`outputs/demo/pricing_diagnostics.png`.

Run a custom experiment:

```bash
mc-engine price \
  --spot 100 \
  --strike 105 \
  --rate 0.04 \
  --dividend-yield 0.01 \
  --volatility 0.25 \
  --maturity 1.5 \
  --type call \
  --simulations 1000000 \
  --seed 42 \
  --antithetic \
  --control-variate \
  --plot outputs/custom.png
```

Add `--json` for a machine-readable result. Run `python examples/benchmark.py`
to compare baseline and variance-reduced estimators at equal path counts.

## Model and estimator

Under the risk-neutral measure with continuous dividend yield `q`:

```text
S_T = S_0 exp((r - q - sigma^2/2)T + sigma sqrt(T) Z)
V   = exp(-rT) E[payoff(S_T)]
```

European products use direct terminal sampling. Generating full paths here would
increase time and memory without adding information.

The result includes the estimate, standard error, confidence interval, simulated
path count, effective independent sample count, and active variance-reduction
method.
