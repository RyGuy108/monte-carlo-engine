# Architecture and numerical design

## Responsibility boundaries

```text
validated inputs (models.py)
            |
            v
standard-normal shocks --> risk-neutral GBM (simulation.py)
                                      |
                                      v
                         terminal prices --> payoff (payoffs.py)
                                      |             |
                                      v             v
                         online moments       analytical oracle
                           (pricing.py)        (analytics.py)
                                      |
                           estimate + uncertainty
                                      |
                           CLI / plots / benchmark
```

The stochastic model does not know about options. The payoff does not know how
prices were generated. The estimator does not own global random state. These
boundaries make it possible to replace one concern without silently changing the
others.

## Pricing measure

The engine simulates geometric Brownian motion under the risk-neutral measure:

```text
dS_t / S_t = (r - q) dt + sigma dW_t
```

For a European option, only the terminal distribution is required:

```text
S_T = S_0 exp((r - q - sigma^2/2)T + sigma sqrt(T) Z),  Z ~ N(0, 1)
```

The discounted estimator is:

```text
V_hat = exp(-rT) * mean(payoff(S_T))
```

This is an option-pricing model, not a forecast of actual returns. A portfolio
VaR model would need a separately specified real-world distribution and separate
backtesting.

## Sampling uncertainty

The reported standard error is the sample standard deviation of independent
estimator observations divided by the square root of their count. A two-sided
normal confidence interval is reported because the central limit theorem applies
to the sample mean; it is not a prediction interval for the asset price.

With antithetic sampling, the average payoff from `(Z, -Z)` is one independent
observation. Counting both paths independently would understate uncertainty.

## Memory behavior

Pricing operates in batches and merges within-batch means, sums of squared
deviations, and co-moments. Temporary memory is therefore `O(batch_size)` rather
than `O(total_simulations)`. The merge equations retain information needed for
the final mean, sample variance, and control-variate coefficient.

## Variance reduction

- **Antithetic variates:** average payoffs produced by `Z` and `-Z`.
- **Control variate:** use discounted terminal stock value, whose expectation is
  known to be `S_0 exp(-qT)`.

Both methods should be compared at equal path counts. They improve precision,
not the underlying model.

## Correctness strategy

Black--Scholes is implemented without SciPy and serves as an independent oracle.
Monte Carlo tests use the estimator's own standard error rather than a brittle
decimal tolerance. Other tests cover deterministic limits, put--call parity,
random-stream reproducibility, batch invariance, and input validation.

