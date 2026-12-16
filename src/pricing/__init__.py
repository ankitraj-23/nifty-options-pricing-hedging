"""European option pricing: Black-Scholes-Merton, analytical Greeks, CRR binomial, Monte Carlo.

Modules
-------
conventions    notation, ACT/365F time to expiry, bar availability, units
black_scholes  closed-form prices, d1/d2, intrinsic value, input validation
greeks         analytical delta, gamma, vega, theta, rho and unit conversions
binomial       Cox-Ross-Rubinstein tree (European, O(N) memory)
monte_carlo    exact-GBM Monte Carlo: standard, antithetic, control variate
validation     no-arbitrage bounds, put-call parity, quadrature reference price
experiments    numerical validation experiments -> reports/pricing_model_validation.json
report         figures and markdown report from that JSON
"""
