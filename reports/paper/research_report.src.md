<!--
Source of reports/research_report.md and reports/research_report.pdf.
Build: PYTHONPATH=src python -m publication.build   (conventions in src/publication/build.py)
Placeholders are filled from committed JSON by src/publication/values.py. Numbers written literally
in this file are model or protocol constants, calendar facts, or data-construction counts that are
checked against the stage reports by tests/test_publication.py (see docs/reproducibility.md).
-->

<!-- abstract -->
How much does more frequent delta rebalancing reduce the risk of a hedged option position, and at what point do transaction costs outweigh the gain? This paper studies the question for NIFTY 50 index options, using one-minute option bars from two vendor archives that cover 2024 and January 2025 to July 2026. Implied volatilities are recovered point in time from put-call parity forwards. Long option positions are then hedged in the spot index under static, daily, hourly, 30-minute and 15-minute schedules, all evaluated on the same paths. The design and replication criteria were frozen before any hedging statistic was computed on a later holdout of {{ho.days}} trading days, evaluated once. Hourly rebalancing reduced the gross standard deviation of discounted hedging P&L relative to a static hedge in all eight primary at-the-money cells, by {{ho.hourly_static.pct_range}}. Rebalancing every 30 or 15 minutes changed gross dispersion by at most {{ho.sd_gross:30min-60min.max_reduction}} index points relative to the next coarser schedule, and none of these differences was significant after multiplicity adjustment. At hypothetical one-way costs of 5 and 10 basis points, 15-minute rebalancing had a higher net root-mean-square error than 30-minute rebalancing in every cell. The hedge is a theoretical spot-index position, prices are last trades rather than quotes, and only {{ho.completion}} of initiated holdout paths could be completed, so all estimates are conditional on paths that survived in the data.

*Keywords:* delta hedging; rebalancing frequency; transaction costs; NIFTY index options; implied volatility; block bootstrap; multiple testing.
<!-- /abstract -->

# Introduction {#sec:intro}

A delta hedge replicates an option only in the limit of continuous trading [@black1973; @merton1973]. In practice the hedge is adjusted at discrete times. Between adjustments the position carries gamma exposure: when the index moves, the option's delta drifts away from the hedge set at the last rebalance. The resulting hedging error shrinks as rebalancing becomes more frequent [@boyle1980; @bertsimas2000]. Each adjustment, however, trades the hedge instrument, and proportional costs grow with turnover [@leland1985; @toft1996]. The choice of frequency is therefore a trade-off between residual risk and cost, and where it settles depends on the option, the holding period and the level of costs.

NIFTY 50 index options suit this measurement. Weekly expiries keep many positions near expiry, where gamma is high, and near-money contracts trade often enough for minute-level prices to exist through most of the session, so one option position can be hedged hourly, every 30 minutes and every 15 minutes on identical paths.

Following a contract through time is the main empirical obstacle. The 2025–26 archive records only the ten strikes on either side of the at-the-money strike for the three nearest expiries. A contract that starts at the money leaves the recorded window once the index has moved far enough, and {{data.vanish.rahul}} of the contracts that expire inside that archive disappear before their last trading day. Missing observations are therefore not random. Paths break most often after large moves, so a backtest that quietly keeps complete paths studies calmer markets than a hedger actually faces. Expiry dates add a second complication: the exchange moved several expiries after listing them, so the settlement date of a contract cannot be read from the weekday or from the date known at entry.

The design follows from these features. Expiries come from the exchange's official daily contract files; each contract is followed by its settled identity but priced with the expiry known on each trade date; every path that cannot be completed is counted; and implied volatilities use only information available at the hedge decision. The hedging specification and replication criteria were developed on 2024 and 2025–26 data and frozen, and five pre-specified comparisons were then evaluated once on {{ho.days}} later trading days.

On that holdout, moving from a static hedge to hourly rebalancing reduced the gross standard deviation of hedging P&L in every primary cell, by {{ho.hourly_static.abs_range}} index points. Thirty-minute rebalancing lowered gross SD relative to hourly in {{ho.sd_gross:30min-60min.n_lower}} of eight cells, and 15-minute relative to 30-minute rebalancing in {{ho.sd_gross:15min-30min.n_lower}}, in each case by at most {{ho.sd_gross:30min-60min.max_reduction}} points; none of these differences was significant after Holm adjustment for the eight cells of each comparison. At 5 or 10 basis points per trade, 15-minute rebalancing had a higher net root-mean-square error (RMSE) than 30-minute rebalancing in every cell. With a spot-index hedge and hypothetical costs, the results describe hedging risk, not a tradable strategy. @fig:pipeline outlines the work from raw data to the holdout evaluation.

![Research pipeline. The top row builds the inputs; the bottom row is the hedging study. The protocol (box 5) was written before any hedging statistic existed, and the holdout (box 8) was evaluated once after reviewer authorisation of a hash-verified manifest.](figures/publication/fig_pipeline.png){#fig:pipeline width=100%}

# Related literature {#sec:lit}

**Replication in discrete time.** @black1973 and @merton1973 show that continuous rebalancing replicates a European option; @black1976 writes the price in terms of the forward, the form used here because forwards are implied from option prices. @boyle1980 derive the distribution of the error from a hedge adjusted at fixed intervals, and @bertsimas2000 show that the error does not vanish at any finite trading frequency, with a standard deviation that scales with the square root of the interval between trades. That scaling provides a benchmark for the simulation engine (@app:derivations) and predicts diminishing returns to finer rebalancing, the pattern the data are asked to confirm or reject.

**Costs and frequency.** Proportional costs make continuous rebalancing infinitely expensive. @leland1985 adjusts the hedging volatility for costs, @hodges1989 treat replication under costs as a utility-maximisation problem, @toft1996 derives the mean–variance trade-off between hedging error and expected cost, and @figlewski1989 shows how such frictions widen the range of arbitrage-free prices. The right frequency therefore depends on the cost level and on how risk is penalised. This study does not solve for an optimal policy; it traces dispersion and net RMSE for fixed schedules across a grid of hypothetical costs.

**Volatility inputs.** Index options show a persistent downside skew, documented for S&P 500 options after 1987 [@rubinstein1994]; @gatheral2006 gives the moneyness and total-variance conventions used to describe it. Fitting the cross-section of prices is not the same as hedging well. @dumas1998 find that deterministic volatility functions hedge no better than an ad hoc Black–Scholes model, @bakshi1997 find that stochastic volatility improves hedging while adding jumps does not, and @hull2017 improve on the Black–Scholes delta by allowing for the empirical relation between volatility and the index. The hedge here uses the Black–Scholes delta at the point-in-time implied volatility of the held strike, a standard practitioner baseline: the study varies the rebalancing frequency, not the delta model. Implied volatilities are found by Newton's method from the starting value of @manaster1982, safeguarded by Brent's method [@brent1973].

**Numerical methods.** The binomial model of @cox1979 converges at rate $1/N$ with an oscillation that depends on the parity of $N$ [@leisen1996]. Monte Carlo [@boyle1977] converges at rate $n^{-1/2}$, and an in-sample control-variate coefficient introduces an $O(1/n)$ bias [@glasserman2003]. Both serve here only to validate the closed form, together with published values from the QuantLib test suite [@quantlib].

**Inference.** Overlapping paths, shared entry dates and near-duplicate call–put pairs violate the independence assumed by the ordinary bootstrap [@efron1979], so dates are resampled in moving blocks [@kunsch1989; @lahiri2003]. Hedging effectiveness follows the variance-reduction measure of @ederington1979. Each comparison is made in eight cells at once, so significance is controlled with Holm's step-down procedure [@holm1979], with the Romano–Wolf procedure, which exploits dependence between test statistics, as a sensitivity [@romano2005; @white2000]. The tests resample under the null hypothesis, as @hall1991 recommend, but do not use the replicate-specific standard errors of a bootstrap-t test (@sec:stats).

# Data and sample construction {#sec:data}

## Sources

Two Kaggle archives of NIFTY option minute bars are used, never modified and verified by SHA-256 before and after every build. The *Senthil* archive covers {{data.senthil.trading_days}} of the 249 trading days of 2024 with full strike chains and NIFTY index minute bars (1,402 expiry-day files). The *Rahul* archive (vendor: Dhan) covers all {{data.rahul.trading_days}} trading days from 2025-01-01 to 2026-07-24 for the three nearest expiries and the ATM $\pm$ 10 strike window, without an index series. Neither contains futures, and because the periods do not overlap, source and period effects cannot be separated.

## Expiries and contract identity

The expiry calendar comes from NSE's official F&O bhavcopies for every date from 2024-01-01 to 2026-08-21 and the circulars that moved expiries after listing, each file recorded with its URL and SHA-256. A contract is identified by its settled expiry, strike and type, never by a vendor's at-the-money label. Each row carries the *point-in-time* expiry listed on the trade date, used for pricing and contract selection, and the *settled* expiry after any realignment, used only to follow a held contract across days.

## Time stamps, spot and cleaning

Bars are labelled by their starting minute (09:15 to 15:29 IST), a convention inferred from the alignment of option and index minute changes, which correlate at {{data.lag0.rahul}} (Rahul) and {{data.lag0.senthil}} (Senthil) at lag zero and at most {{data.lag_other.rahul}} at other lags. A bar labelled 09:15 is therefore usable only from 09:16. The Rahul spot is the median vendor spot across contracts traded in each minute, and lies within $\pm 0.5\%$ of the parity forward implied by NSE end-of-day prices on every trade date.

Unusable rows are quarantined and counted, never deleted, and raw rows equal canonical plus quarantined rows exactly (@tbl:data). Rahul quarantine is mostly stale duplicates and rows of another index; Senthil quarantine is conflicting duplicate records on two April 2024 days. Zero-volume bars ({{data.zero_vol_pct.rahul}} of Rahul and {{data.zero_vol_pct.senthil}} of Senthil rows) keep the minute grid intact but are never treated as fresh prices.

: Data reconciliation by source. IV candidates are canonical rows of unexpired contracts in the regular session with positive volume, a non-stale price above the 0.05 tick floor and a valid spot. Reliable implied volatilities are defined in @sec:ivmethod. {{data.in_both}} contracts (2025 expiries traded in 2024) appear in both sources, so the combined contract count is a union. {#tbl:data}

{{table:data_reconciliation}}

# Option pricing framework {#sec:pricing}

Prices are in index points per unit of the index. Time to expiry $T$ is measured in ACT/365F calendar years to 15:30 IST on the point-in-time expiry date, a modelling convention that treats nights and weekends as volatility time. Rates $r$ and $q$ are continuously compounded. With forward $F = Se^{(r-q)T}$, discount factor $D = e^{-rT}$ and $w = +1$ for a call and $-1$ for a put, the Black–Scholes–Merton price in Black-76 form is

$$
V = D\,w\left[F\,N(w d_1) - K\,N(w d_2)\right], \qquad d_1 = \frac{\ln(F/K)}{\sigma\sqrt{T}} + \frac{\sigma\sqrt{T}}{2}, \qquad d_2 = d_1 - \sigma\sqrt{T}.
$$ {#eq:black}

Put-call parity, $C - P = D(F - K)$, holds by construction. The analytical Greeks are $\Delta = w e^{-qT} N(w d_1)$, $\Gamma = e^{-qT} n(d_1)/(S\sigma\sqrt{T})$, vega $= S e^{-qT} n(d_1)\sqrt{T}$, $\rho = wKTe^{-rT}N(wd_2)$ and

$$
\Theta = -\frac{S e^{-qT} n(d_1)\,\sigma}{2\sqrt{T}} - w\,r K e^{-rT} N(w d_2) + w\,q S e^{-qT} N(w d_1),
$$ {#eq:theta}

with theta per year and vega and rho per unit of volatility and rate. Limiting cases ($T = 0$, $\sigma = 0$) are handled explicitly and invalid inputs raise errors rather than being clipped. The Cox–Ross–Rubinstein tree and an exact-sampling Monte Carlo estimator with antithetic and control variates (the control $e^{-rT}S_T$ has known mean $Se^{-qT}$) serve as independent checks. The closed form is validated against published values, payoff quadrature, a 50-digit evaluation and the parity and partial-differential-equation identities. Agreement among these methods measures numerical error under shared assumptions; it says nothing about how well Black–Scholes prices NIFTY options.

# Implied volatility methodology {#sec:ivmethod}

**Rates.** Reserve Bank of India 91-, 182- and 364-day Treasury-bill auction cut-offs give continuously compounded zero rates, each used only from the day after its release and flat at the 91-day rate below 91 days. Because forwards are implied from parity, the rate barely matters: a 100 bp parallel shift moves reliable implied volatilities by a median of {{iv.rate100.senthil}} (Senthil) and {{iv.rate100.rahul}} (Rahul) volatility points.

**Forwards.** Calls and puts traded in the same minute at a common strike give $F_K = K + (C - P)/D$. An option at strike $K$ uses the median of $F_{K'}$ over the five nearest matched strikes *excluding $K$*, so no option enters its own forward; at least two pairs within a 0.2% range are required. No forward is carried from another minute. The implied yield $q = r - \ln(F/S)/T$ therefore mixes dividends, any funding wedge between the options market and Treasury bills, and asynchronous last trades; at a one-day maturity a one-basis-point error in $F/S$ moves it by 3.65 percentage points, and without futures it cannot be validated.

**Inversion and reliability.** The implied volatility solves @eq:black for the row's $F$, $D$ and $T$; prices outside the no-arbitrage bounds are classified rather than solved. Two rules decide whether a solution is reliable. Prices sit on a 0.05-point tick, so the implied volatilities at the observed price minus and plus half a tick are computed by re-inversion, and the *full width* between them must not exceed one volatility point; low-vega options fail this test. The forward's own uncertainty must also move volatility by no more than one point, measured as $D\,|\Delta^{\mathrm{fwd}}|\,\delta F/\text{vega}$, with $\delta F$ half the cross-strike forward range and at least one tick. Every other outcome receives a recorded status (@tbl:ivstatus).

**Summaries.** Day-level statistics use 14:30–14:59 IST medians. The 25-delta risk reversal is the call minus put implied volatility at forward deltas of $\pm 0.25$, interpolated without extrapolation; negative values indicate a downside skew. Volatility regimes use lagged measures with expanding-window terciles, so no classification uses same-day or later information.

# Dynamic delta hedging methodology {#sec:hedging}

## Positions and schedules

Each path holds one long option on one unit of the index, hedged with a fractional position in the spot index at the observed minute spot (short for a call, long for a put). Without futures prices the hedge is theoretical: basis, roll, margin and lot sizes are outside the model.

On every trading day, for each expiry rank $r \in \{1, 2, 3\}$ (the $r$-th nearest point-in-time expiry), each type and each moneyness level, one contract is selected from the bar labelled 09:15, at the 09:16 decision. At the money (ATM) means the strike nearest the spot; out of and in the money (OTM, ITM) mean the strikes nearest $S(1 \pm 1\%)$ on the appropriate side. Paths last $H \in \{1, 2, 3, 5\}$ trading days, shortened to the contract's expiry day when that comes first, which is known at entry. Six strategies run on each path: unhedged, static (entry hedge only), daily (the grid bar labelled 15:15), and 60-, 30- and 15-minute grids anchored at the 09:15 bar; @sec:timing gives the corresponding decision and fill times. For one-day paths the daily schedule coincides with the static one. The four horizons of one entry share the same position and early days, so path configurations are not independent trades.

## Information and execution timing {#sec:timing}

The timing convention separates four instants (@fig:timeline). A bar labelled $g$ covers the minute that starts at $g$. Its close, its volume and the spot recorded with it become available at the end of that minute. The hedge decision for grid bar $g$ is taken at that instant, $\tau_g$. The decision may use reliable implied-volatility rows available by $\tau_g$ and at most 15 minutes old, together with the spot of bar $g$. The volatility comes from the out-of-the-money leg at the held strike, otherwise from the held contract. The trade is filled at the close of the first of the next five bars that has a valid spot; option trades also require a traded, non-stale option bar. The earliest fill is therefore one minute after $\tau_g$ and the latest five minutes after it. For the entry bar labelled 09:15 the decision is at 09:16 and the fill between 09:17 and 09:21 IST. The planned exit uses the bar labelled 15:15 in the same way, with fills between 15:17 and 15:21. If no eligible implied volatility, spot or fill exists, the rebalance is missed and the previous hedge is kept. Nothing is forward-filled.

![Decision, information and execution timing for a rebalance at grid bar $g$. Bars are labelled by their starting minute, so bar $g$ is complete at the decision instant $\tau_g$; fills occur at the close of one of the next five bars.](figures/publication/fig_timeline.png){#fig:timeline width=100%}

## Hedge ratio

With the selected row's $\sigma$, $F$, $D$, $T$ and spot $S$, the held option's undiscounted forward delta $\Delta^{\mathrm{fwd}} = N(d_1)$ (call) or $N(d_1) - 1$ (put) is recomputed, and the signed hedge quantity is

$$
h_g = -\Delta^{S}, \qquad \Delta^{S} = D\,\frac{F}{S}\,\Delta^{\mathrm{fwd}} .
$$ {#eq:delta}

Under a fixed carry rate this equals the Black–Scholes delta with $q = r - \ln(F/S)/T$ (@app:derivations); the additive-basis alternative $D\,\Delta^{\mathrm{fwd}}$ and a delta updated to the decision instant are sensitivities.

## Self-financing accounting

Let fills $i = 0, \ldots, n$ occur at times $t_i$ with spot $S_i$ and signed hedge $h_i$ after the trade, with $h_{-1} = 0$ and $h_n = 0$, and let $\delta h_i = h_i - h_{i-1}$. Fill 0 buys the option at $P_0$ and fill $n$ sells it at $P_n$. With zero initial wealth, a one-way cost rate $k$ on traded notional and the 91-day Treasury-bill rate $r_i$ known on the day each accrual interval starts,

$$
C_0 = -P_0 - \delta h_0 S_0 - c_0, \qquad C_i = C_{i-1}\,e^{r_{i-1}(t_i - t_{i-1})} + \kappa_i - \delta h_i S_i - c_i, \qquad c_i = k\,|\delta h_i|\,S_i ,
$$ {#eq:cash}

with $P_n$ credited at the final fill. Positive and negative balances accrue at the same rate, overnight and over weekends. The index pays no dividends in the baseline ($\kappa_i = 0$); in an implied-carry sensitivity the hedge earns $\kappa_i = h_{i-1} q_{i-1} S_{i-1}(t_i - t_{i-1})$. Terminal P&L is $\Pi = C_n$, discounted to entry as $\tilde\Pi = \Pi\exp(-\sum_j r_j \Delta t_j)$. It decomposes exactly as

$$
\Pi = (P_n - P_0) + \sum_{i=0}^{n-1} h_i (S_{i+1} - S_i) + \sum_i \kappa_i + \Phi - \sum_i c_i G_i, \qquad G_i = \exp\Big(\sum_{j \ge i} r_j \Delta t_j\Big),
$$ {#eq:decomp}

where $\Phi$ is interest on the non-cost cash flows. Because $\Pi$ is linear in $k$, $\tilde\Pi(k) = \tilde\Pi(0) - k\,A$ with $A = e^{-\sum_j r_j \Delta t_j}\sum_i |\delta h_i| S_i G_i$, so one zero-cost run yields every cost scenario exactly. Hedge costs of 0, 0.5, 1, 2, 5 and 10 basis points one way, including the initial trade and the final unwind, are scenarios rather than calibrated charges. Option costs are zero in the baseline, so that cost differences reflect only the hedging frequency.

## Completion and attrition

A path is *initiated* when an eligible implied volatility exists at entry and the entry fills, *completed* when the exit fills and *broken* otherwise. Broken paths have no P&L, because no exit price is invented. Every completed path is used by all six strategies, so strategy comparisons are matched by construction.

# Statistical methodology {#sec:stats}

## Metrics

For a cell (source, horizon, type and moneyness) with completed paths $p = 1, \ldots, n$ and discounted P&L $x_p$, the primary metric is the sample standard deviation of $x_p$ without costs, called gross SD. Net $\mathrm{RMSE} = (n^{-1}\sum_p x_p^2)^{1/2}$ measures dispersion about zero and so also penalises the mean, including the drag that costs create. Hedging effectiveness [@ederington1979] is

$$
\mathrm{HE} = 1 - \frac{\operatorname{Var}(x^{\mathrm{hedged}})}{\operatorname{Var}(x^{\mathrm{unhedged}})}
$$ {#eq:he}

on the same paths. It is a variance reduction: an HE of 0.94 corresponds to an SD reduction of $1 - \sqrt{0.06} = 75.5\%$. The break-even cost between two schedules is the smallest one-way rate at which the finer schedule's net RMSE reaches the coarser one's; because $x_p$ is linear in the cost rate, it is the root of a quadratic (@app:derivations).

## Bootstrap tests

Inference resamples the distinct entry dates of a cell in moving blocks [@kunsch1989; @lahiri2003]. A replicate reweights each path by the number of times its date is drawn, and every strategy is recomputed with the same weights, so comparisons remain paired. All cells in a family share the same date draws, preserving their dependence; calls and puts at one strike are close to replicas once hedged (correlations of hedged P&L of {{dev.cepe_corr}} in the development headline cells).

For a cell with observed difference $\hat D = m(\text{finer}) - m(\text{coarser})$ and replicates $\hat D^*_b$, let $s$ be the standard deviation of the replicates. The statistics are $T = \hat D/s$ and $T^*_b = (\hat D^*_b - \hat D)/s$, and

$$
p = \frac{1 + \#\{b : |T^*_b| \ge |T|\}}{B_{\mathrm{valid}} + 1}.
$$ {#eq:pvalue}

Each cell is thus tested with a two-sided, null-centred moving-block bootstrap test: the replicates are centred on the estimate, so the reference distribution satisfies the null hypothesis, as @hall1991 recommend. Because the same $s$ scales $T$ and every $T^*_b$, the marginal $p$-value equals the share of replicates with $|\hat D^*_b - \hat D| \ge |\hat D|$; no standard error is re-estimated within replicates, as a bootstrap-t test would require. The protocol describes these statistics as studentised. The common scale does matter in the Romano–Wolf step-down procedure, which compares the maximum of the scaled statistics across cells and so puts cells with different variability on the same footing. These tests are distinct from the percentile confidence intervals reported alongside them, which are the 2.5% and 97.5% quantiles of the uncentred replicates $\hat D^*_b$. Holm's adjustment is applied within each family of eight, with Romano–Wolf as a sensitivity. Cells with fewer than 30 paths, too few distinct dates or a degenerate bootstrap spread receive $p = 1$ and stay in the family. Percentile intervals are reported unadjusted, so an interval that excludes zero can coexist with a Holm-adjusted $p$ above 0.05.

## Development and holdout samples

The *development sample* comprises Senthil 2024 and Rahul trade dates before 2026-04-01; the hedging design, cost grid, metrics and statistical procedures were set there. Its multiplicity families of 48 cells (two sources, four horizons, two types, three moneyness levels) were added during a methodological review, after the development results had been seen.

The *holdout* comprises Rahul trade dates from 2026-04-01 to 2026-07-24. It was not untouched before evaluation. Its rows were processed and inspected for data quality during the implied-volatility work, and two of the twelve days used to calibrate the 0.2% forward-dispersion threshold fell in the holdout; the threshold was later re-checked on development days alone and the decision did not change. No hedging P&L or other economic statistic had been computed on the holdout when the hedging methodology and replication criteria were frozen. The protocol defines five primary families, each consisting of the same eight Rahul ATM cells (four horizons, calls and puts, expiry ranks pooled): gross SD for 60 minutes minus static, 30 minus 60 minutes, and 15 minus 30 minutes, and net RMSE for 15 minus 30 minutes at 5 and at 10 bp. Each family uses $B = 10{,}000$, block length 10 (sensitivities 5 and 20) and Holm adjustment within the family. A development finding is *replicated* if the holdout estimate has the development sign in at least six of eight cells and at least four are Holm-significant in that direction, *contradicted* if at least four are significant in the opposite direction, and *inconclusive* otherwise. Because development families contain 48 cells and holdout families eight, replication is scored cell by cell rather than by comparing significance counts.

# Pricing and numerical validation {#sec:pricingres}

The pricing experiments use labelled synthetic inputs ($S = 24{,}000$, $r = 6.5\%$, $q = 1.2\%$) and a grid of 250 contracts with maturities of 1 to 90 days and volatilities of 10% to 40%. @tbl:pricing summarises the evidence; the full study is in [[reports/pricing_model_validation.md|the pricing validation report]].

: Numerical validation of the pricing engine on synthetic inputs. These are numerical errors under shared model assumptions, not measures of empirical pricing accuracy. {#tbl:pricing}

| Check | Result |
|:----------------------------------------------------|:--------------------------------------------------------------------------|
| Published values (QuantLib test suite), {{pricing.published}} values to four decimals | {{pricing.within_half_unit}} within half a unit of the last digit; all {{pricing.within_1e4}} within the suite's $10^{-4}$ tolerance; the two exceptions are published one unit high |
| Payoff quadrature, {{pricing.grid_contracts}} contracts | maximum absolute difference {{pr.quad_max}} points |
| 50-digit reference, 600 contracts | maximum relative error {{pricing.price_max_rel}} (price), {{pricing.greek_max_rel}} (Greeks) |
| Put-call parity and no-arbitrage bounds | maximum residual {{pricing.parity_resid}} points; {{pricing.bound_violations}} violations |
| CRR tree, RMSE over the grid | {{pr.crr_rmse_100}}, {{pr.crr_rmse_500}} and {{pr.crr_rmse_2000}} points at $N$ = 100, 500 and 2,000 |
| Monte Carlo, ATM 30-day call, $n = 10^6$ | RMSE {{pr.mc_atm_1e6.standard}} (standard), {{pr.mc_atm_1e6.antithetic}} (antithetic), {{pr.mc_atm_1e6.control_variate}} (control variate) points |
| Interval coverage | {{pr.cov_large}} with at least 1,000 expected informative paths; {{pr.cov_small}} with fewer than 100 |
| In-sample control-variate bias (paired with the exact-coefficient estimator) | up to {{pr.cv_bias_100}} of one run's SD at $n = 100$ and {{pr.cv_bias_ge1000}} at $n \ge 1{,}000$; direct mean-error estimate {{pr.cv_bias_direct_100}} and {{pr.cv_bias_direct_ge1000}} |
| Throughput (single process, i7-13620H) | {{pr.prices_per_s}} M prices/s; {{pr.greeks_per_s}} M prices with five Greeks/s |

Agreement with the full-precision references is at the level of float64 rounding. The published values are a different check, being rounded to four decimals; the two that miss by slightly more than half a unit are shown by quadrature to have been rounded up in the source. At the money the tree's error changes sign with the parity of $N$ ({{pr.crr_flips}} consecutive steps; @fig:crr), as @leisen1996 describe. Monte Carlo interval coverage, judged with Wilson intervals [@wilson1927], is close to nominal only when enough paths finish in the money. The control variate beats antithetic sampling on {{pr.cv_beats_anti}} subset contracts, with variance-reduction factors of {{pr.cv_vrf_atm}} at the money (@fig:vr).

![Cox–Ross–Rubinstein convergence. Left: signed error for an ATM 30-day call by number of steps. Right: maximum, median and root-mean-square absolute error over 30 subset contracts on logarithmic axes, with a slope $-1$ reference.](figures/publication/fig_crr.png){#fig:crr width=100%}

![Monte Carlo variance-reduction factors relative to standard sampling at $n = 100{,}000$ (200 seeds per contract), by moneyness, maturity and method.](figures/publication/fig_vr.png){#fig:vr width=100%}

# Historical implied volatility {#sec:ivres}

Of {{iv.candidates}} candidate rows, {{iv.zero_maturity}} expiry-day 15:29 bars have zero maturity, and {{iv.reliable}} of the remaining {{iv.positive_maturity}} ({{iv.reliable_share_pos}}) yield a reliable implied volatility (@tbl:ivstatus). The statuses reconcile exactly with the candidate count, and a synthetic test of {{iv.syn_cases}} cases recovers the true volatility to within {{iv.syn_max_err}} wherever the solver converges.

: Final implied-volatility status of every candidate row (configuration digest {{iv.config_digest}}). {#tbl:ivstatus}

{{table:iv_status}}

The most stable regularity in the implied volatilities is a downside skew (@fig:skew). The 25-delta risk reversal is negative on {{iv.rr_share.senthil}} of trade days in each Senthil maturity bucket from 2 to 90 days, and on {{iv.rr_share.rahul}} of days in each Rahul bucket from 2 to 30 days; Rahul's strike window contains too few longer-dated observations to estimate it beyond 30 days. All {{iv.rr_ci}} robustness intervals in those buckets lie below zero. Its size differs, {{iv.rr_mean.senthil}} volatility points in Senthil 2024 against {{iv.rr_mean.rahul}} in Rahul 2025–26, and source and period cannot be separated.

![ATM implied volatility and 25-delta risk reversal for the nearest expiry with 5–9 calendar days to expiry (14:30–14:59 IST medians), development period only. Negative risk reversals indicate a downside skew.](figures/publication/fig_skew.png){#fig:skew width=100%}

The term-structure evidence is weaker: with regimes classified by lagged volatility, the front of the ATM term structure is significantly more inverted after volatile periods in {{iv.term_sig.rahul}} slope definitions for Rahul but only {{iv.term_sig.senthil}} for Senthil.

Two patterns reflect the calendar-time convention. Front-expiry ATM implied volatility falls between morning and close on {{iv.drift_share.senthil}} (Senthil) and {{iv.drift_share.rahul}} (Rahul) of days, by {{iv.drift_mean.senthil}} and {{iv.drift_mean.rahul}} on average; a trading-time clock would predict a larger fall, so the convention explains the sign but not necessarily all of the drift. The expiry-day collapse of the expiring contract's volatility ({{iv.expiry_collapse.senthil}} in Senthil) is not a clock effect, and its cause is unresolved.

For Rahul the implied yield is negative ({{iv.q_rahul_10_20}} at 10–20 days, with intervals below zero at 2–20 days), plausibly because the options market's financing rate exceeded the Treasury-bill cut-off in 2025–26, which cannot be verified without futures. Rahul's vendor implied volatilities imply expiry instants shifted by a constant {{iv.vendor_off_b}} hours from August 2025 and {{iv.vendor_off_c}} hours from December 2025, and are never substituted for the recovered values. Butterfly-spread violations beyond price rounding fall from {{iv.bfly_orig.senthil}} (Senthil) and {{iv.bfly_orig.rahul}} (Rahul) of eligible triples to {{iv.bfly_strict.senthil}} and {{iv.bfly_strict.rahul}} under the strictest liquidity and synchronisation filters. That pattern is consistent with asynchronous last trades in thin legs, and no surface here is claimed to be arbitrage-free.

# Development hedging results {#sec:dev}

@tbl:waterfall reconciles every configuration from potential entries to completed paths. Under the baseline exit rule, {{dev.senthil.completed}} Senthil and {{dev.rahul.completed}} Rahul configurations completed ({{dev.completed_total}} in all), with completion rates of {{dev.senthil.completion}} and {{dev.rahul.completion}}. The gap reflects Rahul's narrow strike window.

: Sample reconciliation under the baseline exit rule. Each trading day has 72 potential configurations (three expiry ranks, two types, three moneyness levels, four horizons). Counts are configurations, not independent trades. {#tbl:waterfall}

{{table:sample_waterfall}}

In all 16 ATM development cells, hourly rebalancing lowers gross SD relative to a static or daily hedge (@tbl:devsd). Beyond hourly the gains are small and uneven, and in the Rahul five-day cells the 15-minute SD exceeds the 30-minute SD. After Holm adjustment over 48 cells (@tbl:devmult), static-to-hourly reductions are significant in {{dev.mult.sd_gross:60min-static.holm_neg}}, the 60-to-30-minute reduction in {{dev.mult.sd_gross:30min-60min.holm_neg}} (against {{dev.mult.sd_gross:30min-60min.ci_neg}} unadjusted intervals excluding zero), and the 15-minute cost penalty relative to 30 minutes in {{dev.mult.rmse_net_5bp:15min-30min.holm_pos}} cells at 5 bp and {{dev.mult.rmse_net_10bp:15min-30min.holm_pos}} at 10 bp. Headline-cell break-even costs are {{dev.be.15min-30min}} bp for 15 against 30 minutes and {{dev.be.30min-60min}} bp for 30 against 60 minutes.

: Development gross SD of discounted P&L (index points per option unit) by strategy for the ATM cells, and hedging effectiveness of 15-minute rebalancing. For $H = 1$ the daily schedule equals the static one. {#tbl:devsd}

{{table:dev_atm_sd}}

: Development multiplicity-adjusted inference (48 cells per family; block 10; $B = 10{,}000$). Entries count cells in which the finer schedule is significantly lower / higher. "SD: 60 $-$ static" is gross SD at 60 minutes minus static; "RMSE 5 bp: 15 $-$ 30" is net RMSE at 5 bp, 15 minus 30 minutes. {#tbl:devmult}

{{table:dev_multiplicity}}

Several development diagnostics bear on the holdout results. An exact decomposition of hedged P&L by 15-minute segment attributes about {{dev.budget_share}} of the excess 15-minute variance in the Rahul five-day ATM cells to the {{dev.budget_paths}} positions held through the 2026-02-01 Union Budget session, through intraday re-hedging rather than the overnight gap. The same decomposition assigns {{dev.vega_share}} of five-day hedged variance to changes in implied volatility and {{dev.overnight_share}} to overnight segments, components that more frequent delta trading cannot remove. These are development-sample measurements and were not repeated on the holdout. On a simulated Black–Scholes market, the engine's schedule implies an intraday SD ratio of {{syn.theory}} between 15- and 60-minute hedging; three seeds give {{syn.sims}} (@app:derivations). Independent recomputations of the accounting agree with the engine to within {{dev.audit_max}} points over {{dev.audit_ledgers}} ledgers and {{dev.recon_max}} points on {{dev.recon_paths}} paths rebuilt from raw rows. Reweighting for survivorship on entry-time variables changes the 15-minute SD by at most {{dev.ipw_max}}; a diagnostic reweighting on the realised move changes it by up to {{dev.retro_max}}.

# Out-of-sample evaluation {#sec:holdout}

## Sample

The holdout covers {{ho.days}} trading days. Of {{ho.initiated}} initiated baseline configurations, {{ho.completed}} completed ({{ho.completion}}) and {{ho.broken}} broke, against {{dev.rahul.completion}} completion in Rahul development (@tbl:waterfall). The eight primary cells contain {{ho.atm.initiated}} initiated and {{ho.atm.completed}} completed configurations ({{ho.atm.n_range}} per cell) from at most {{ho.primary_dates}} entry dates, or about eight non-overlapping ten-day windows, so path counts overstate the effective information. Missed 15-minute rebalances rose to {{ho.missed15_rate}} of scheduled decisions from {{dev.missed15_rate}} in development, almost all for lack of an implied volatility within 15 minutes.

## Primary comparisons

@tbl:primary, @fig:effectssd and @fig:effectsrmse report the five families; per-cell estimates are in @app:tables.

: Holdout primary families: eight Rahul ATM cells each; block 10; $B = 10{,}000$; Holm and Romano–Wolf within family. Differences are finer minus coarser in index points per option unit; "SD" is gross SD and "RMSE 5 bp" is net RMSE at 5 bp. {#tbl:primary}

{{table:ho_primary}}

Hourly rebalancing lowered gross SD relative to the *static* hedge in all eight cells, every difference Holm-significant: {{ho.hourly_static.abs_range}} index points, or {{ho.hourly_static.pct_range}} of the static SD. Hourly against daily rebalancing was not a primary family, although its unadjusted intervals lie below zero in all six multi-day cells.

Once costs are included the finest schedule is penalised: at 5 and at 10 bp, 15-minute rebalancing had a significantly higher net RMSE than 30-minute rebalancing in all eight cells, by {{ho.rmse_net_5bp:15min-30min.range}} and {{ho.rmse_net_10bp:15min-30min.range}} points.

The two comparisons between intraday schedules are inconclusive. Thirty-minute rebalancing had the lower gross SD in all eight cells, as in development, by {{ho.sd_gross:30min-60min.range}} points. Unadjusted intervals exclude zero in {{ho.30_60.ci_neg}} cells, but none survives the Holm adjustment. For 15 against 30 minutes the development pattern, a higher 15-minute SD at horizons of two to five days, did not recur: the holdout differences range from {{ho.sd_gross:15min-30min.range}} points, agree with the development direction in {{ho.sd_gross:15min-30min.agrees}} cells, and none is significant in either direction. No family was contradicted.

![Holdout gross-SD families: differences (finer minus coarser) with unadjusted 95% paired moving-block bootstrap intervals; filled markers are Holm-significant. Grey diamonds show the matching Rahul development estimates.](figures/publication/fig_effects_sd.png){#fig:effectssd width=100%}

![Holdout net-RMSE families: 15-minute minus 30-minute net RMSE at 5 and 10 bp one-way hypothetical hedge costs, with unadjusted 95% intervals.](figures/publication/fig_effects_rmse.png){#fig:effectsrmse width=100%}

## Economic magnitudes

Holdout hedging effectiveness is {{ho.he_static}} for the static hedge and {{ho.he_hourly_or_finer}} at hourly or finer frequency, equivalent to SD reductions of {{ho.sdred_hourly_or_finer}} (Rahul development: {{dev.rahul.he_hourly_or_finer}}; @fig:sdfreq).

![Gross SD of discounted P&L by rebalancing strategy for the eight primary cells, holdout (solid) and Rahul development (dashed).](figures/publication/fig_sd_frequency.png){#fig:sdfreq width=100%}

The five-day ATM call cell ({{ill.n}} completed paths) illustrates what these figures mean in index points; it illustrates the pre-specified evidence and does not replace it. Unhedged, the discounted P&L has an SD of {{ill.sd.unhedged}} points. A static hedge cuts this to {{ill.sd.static}} and hourly rebalancing to {{ill.sd.60min}}. Halving the interval to 30 minutes and again to 15 minutes lowers it only to {{ill.sd.30min}} and {{ill.sd.15min}}. Costs reverse the ranking among the intraday schedules. At 5 bp, net RMSE is {{ill.rmse5.60min}} points at 60 minutes, {{ill.rmse5.30min}} at 30 minutes and {{ill.rmse5.15min}} at 15 minutes (static: {{ill.rmse5.static}}). The 15-minute hedge trades about {{ill.trades15}} times per path against {{ill.trades60}} for the hourly hedge, and its mean discounted cost at 5 bp is {{ill.cost5.15min}} points against {{ill.cost5.60min}}.

A lower SD can therefore come with a higher RMSE: costs shift the whole P&L distribution downwards, which SD ignores and RMSE, measured about zero, includes. The same distinction explains how dispersion can fall while the average outcome stays negative. Before costs, the mean discounted P&L in this cell is {{ill.mean0.unhedged}} points unhedged, {{ill.mean0.static}} under a static hedge and between {{ill.mean0.60min}} and {{ill.mean0.15min}} for the intraday hedges. A delta hedge removes directional exposure but not exposure to time decay or implied-volatility changes; the holdout outputs do not decompose the mean by source, so the cause of the negative average is not identified, and it says nothing about the profitability of a tradable strategy.

Net of costs the ordering depends on the cost level (@fig:rmsecost); at 5 bp the hourly schedule has the lowest point net RMSE among hedged strategies in all eight cells, though this was not a tested hypothesis. Break-even costs (@tbl:breakeven) are well identified for hourly against static hedging ({{ho.be.60min-static.range}} bp) but poorly identified for 30 against 60 minutes and for 15 against 30 minutes ({{ho.be.30min-60min.poor}} and {{ho.be.15min-30min.poor}} cells). With break-evens that vary by cell and cannot be located precisely, the results do not identify a universally optimal frequency.

![Holdout net RMSE against the one-way hypothetical hedge cost for the eight primary cells. Points are the six cost scenarios; lines only join them.](figures/publication/fig_rmse_cost.png){#fig:rmsecost width=100%}

: Holdout RMSE break-even costs (one-way bp on hedge notional) with paired block-bootstrap 95% intervals (2,000 replicates). † marks a poorly identified interval (lower end 0, unbounded upper end, or upper/lower ratio above 3). "Dev." is the development point value; "none" means the finer schedule was not better even at zero cost. {#tbl:breakeven}

{{table:ho_break_even}}

## Differences from development

The direction of the replicated findings held, but magnitudes moved with the period: the static-to-hourly reduction was larger at five days and smaller at two, the mean P&L of hedged long puts was more negative at every horizon, completion fell and missed rebalances roughly doubled. The holdout aggregates do not identify the causes.

# Robustness and sensitivity {#sec:robust}

**Block length.** Replication is scored at block length 10. At blocks of 5 and 20 days the replicated families keep all eight cells significant. One 30-against-60-minute cell becomes Holm-significant at block length 20, which leaves the classification unchanged (@tbl:blocks).

: Block-length sensitivity of the holdout primary families: Holm-significant cells with the finer schedule lower / higher, and the Romano–Wolf count. {#tbl:blocks}

{{table:ho_blocks}}

**Delta inputs and carry.** Updating spot and maturity to the decision instant, the additive-basis delta, the trading-time clock and the exploratory same-day volatility fallback each change hedged SDs by at most {{ho.delta_scen_max}} (@tbl:scenarios). Removing financing mainly shifts means. Adding the option-implied carry to the hedge has the largest effect, up to {{ho.implied_carry_max}} of hedged SD in the holdout against {{dev.implied_carry_max}} in development, concentrated in multi-day calls. The no-dividend baseline remains the frozen design, and the larger holdout sensitivity is not explained by the saved aggregates.

: Scenario sensitivities over the eight ATM cells: maximum absolute relative change of the 60-, 30- and 15-minute gross SDs, and maximum absolute change of the 15-minute mean P&L, relative to the baseline. {#tbl:scenarios}

{{table:ho_scenarios}}

**Exit rules and subsamples.** Restricting to paths that can reach their full horizon changes hedged SDs by at most {{ho.full_horizon_max}}, and an exit rule that liquidates once the strike is more than 1.5% from the spot raises completion to {{ho.e2_completion}} (development {{dev.rahul.e2_completion}}). In these subsamples and in paths without missed rebalances, only the non-significant 15-against-30-minute differences change sign.

**Moneyness.** The secondary OTM and ITM families point the same way: hourly beats static in {{ho.sec.OTM.hourly}} (OTM) and {{ho.sec.ITM.hourly}} (ITM) of eight cells after Holm adjustment, and the 15-minute cost penalty is significant in seven or eight of eight cells at 5–10 bp (@app:tables).

**Survivorship.** Completion depends strongly on the realised move (@fig:surv, @tbl:surv). In the largest-move tercile, completion at five days was {{ho.large_tercile_h5}} in the holdout against {{dev.large_tercile_h5}} in development. Broken paths have no identified P&L, and nothing guarantees that their losses would have affected all strategies equally; matching makes comparisons consistent within the surviving sample without removing the selection. Because survivors over-represent small moves, completed-path SD levels probably understate hedging risk, while the direction of any bias in the differences between frequencies is not identified.

![Completion rate by tercile of the absolute log spot move to the planned exit (calls and puts combined per horizon), Rahul development and holdout ATM cells.](figures/publication/fig_survivorship.png){#fig:surv width=100%}

: Holdout survivorship by ATM cell: completion by move tercile (small / middle / large), median absolute log move of completed and broken paths, and the 15-minute SD after retrospective tercile reweighting (a diagnostic that uses the realised move). {#tbl:surv}

{{table:ho_survivorship}}

# Limitations {#sec:limits}

The most consequential limitation is the hedge instrument. A fractional position in the price index at the observed minute spot stands in for NIFTY futures, which neither archive contains, so basis risk, roll, margin and lot granularity are absent. Option fills are last trades in a minute rather than executable quotes, and costs are hypothetical rates, not measured spreads or market impact.

The second is survivorship. Every estimate is conditional on paths that could be completed. Completion was lower in the holdout ({{ho.completion}} against {{dev.rahul.completion}} in Rahul development) and fell steeply with the size of the move, so completed and initiated paths are different populations.

The holdout is short: {{ho.days}} trading days with overlapping paths carry limited effective information, roughly that of eight non-overlapping ten-day windows. This limits the precision of the estimated differences, and the inconclusive families do not establish equivalence. It was also inspected for data quality and contributed two days to a threshold calibration before evaluation, although no economic statistic had been computed on it.

The inputs carry their own uncertainty: calendar-time implied volatilities up to 15 minutes old, carry inferred from parity forwards on asynchronous closes, a derived spot for Rahul, and Rahul's ATM $\pm$ 10 strike window. The residual-risk decomposition was computed on development data only.

Finally, the scope is narrow: one index, two vendors, two non-overlapping periods and a holdout of under four months, with associations measured for fixed schedules only.

# Conclusion {#sec:conclusion}

For long NIFTY index options, most of the reduction in hedging risk available from delta rebalancing came from moving from a static hedge to hourly adjustment. On the holdout this step reduced the gross standard deviation of discounted P&L by {{ho.hourly_static.abs_range}} index points, or {{ho.hourly_static.pct_range}}, in all eight primary cells, and hedging effectiveness at hourly or finer frequency was {{ho.he_hourly_or_finer}}. Beyond hourly, the changes were much smaller. Thirty-minute rebalancing had a lower gross SD than hourly rebalancing in {{ho.sd_gross:30min-60min.n_lower}} of eight cells and 15-minute rebalancing a lower gross SD than 30-minute rebalancing in {{ho.sd_gross:15min-30min.n_lower}}, by at most {{ho.sd_gross:30min-60min.max_reduction}} and {{ho.sd_gross:15min-30min.max_reduction}} points respectively, and no difference was significant after Holm adjustment.

Costs reverse the ordering of the two finest schedules. At hypothetical one-way costs of 5 and 10 basis points on traded index notional, the net RMSE of 15-minute rebalancing exceeded that of 30-minute rebalancing in every cell, by {{ho.rmse_net_5bp:15min-30min.range}} and {{ho.rmse_net_10bp:15min-30min.range}} points. The extra turnover adds a cost drag that shifts the P&L distribution downwards, and RMSE, measured about zero, records that shift while SD does not. A higher net RMSE therefore describes a larger expected squared hedging error, not a trading loss, and this study makes no profitability claim. The RMSE break-even cost between 15- and 30-minute rebalancing has point estimates of {{ho.be.15min-30min.range}} bp, but none of the eight bootstrap intervals is well identified: {{ho.be.15min-30min.n_zero}} extend to zero, and in the other {{ho.be.15min-30min.n_wide}} the upper end exceeds three times the lower. No upper interval end exceeds {{ho.be.15min-30min.max_upper}} bp, but within that range the break-even is not located.

These estimates come from paths that survived. Only {{ho.completion}} of initiated holdout paths reached their exit, and survival was least likely after large index moves, when hedging matters most. The P&L of the broken paths is unknown, so neither the true level of hedging risk nor the direction of any bias in the comparisons can be recovered. The short holdout also limits the precision of the comparisons between 60-, 30- and 15-minute hedging, and their inconclusive classification does not establish that the schedules are equivalent.

Three extensions would address the main constraints. Hedging with NIFTY futures at observed prices would replace the theoretical spot-index position and introduce the basis and roll risk that a practitioner actually bears. Bid–ask quotes for options and futures would replace hypothetical cost rates with measured execution costs. An archive with full strike chains over a longer period would reduce survivorship and allow the residual-risk decomposition, so far computed only on development data, to be repeated out of sample.

# References {-}

::: {#refs}
:::

```{=latex}
\clearpage
```

<!-- appendix -->

# Detailed holdout tables and supporting materials {#app:tables}

The tables below report every primary-family cell. "Dev." is the matching Rahul development estimate, intervals are unadjusted 95% paired moving-block bootstrap intervals (block 10, $B = 10{,}000$), and $p_{\mathrm{Holm}}$ is adjusted within the family of eight. Differences are in index points per option unit.

: Gross SD, 60 minutes minus static (left) and 30 minus 60 minutes (right), per cell. {#tbl:detailsda}

{{table:ho_detail_sd_a}}

: Gross SD, 15 minus 30 minutes, per cell. {#tbl:detailsdb}

{{table:ho_detail_sd_b}}

: Net RMSE, 15 minus 30 minutes, at 5 bp (left) and 10 bp (right), per cell. {#tbl:detailrmse}

{{table:ho_detail_rmse}}

: Holdout gross SD by strategy (index points), hedging effectiveness at 60 and 15 minutes with the per-cell bootstrap interval (block $\max(5, 2H)$, 2,000 replicates), and the development HE at 15 minutes. {#tbl:sdhe}

{{table:ho_sd_he}}

: Holdout net RMSE (index points) by one-way hedge cost; each entry gives static / 60 / 30 / 15 minutes. The 0.5 and 1 bp scenarios are in the holdout report. {#tbl:rmsecost}

{{table:ho_rmse_cost}}

: Secondary OTM and ITM families (separate date draws; not part of the replication score). {#tbl:secondary}

{{table:ho_secondary}}

: Supporting reports in the repository. {#tbl:supporting}

| Material | Content |
|:----------------------------------------------|:--------------------------------------------------------------------------|
| [[reports/hedging_holdout.md\|Holdout evaluation report]] | single holdout run, full statistical appendix, output checks |
| [[reports/hedging_development.md\|Development hedging report]] | development results, methodological review, diagnostics |
| [[reports/phase5_protocol.md\|Frozen protocol]] | design, metrics and holdout specification |
| [[reports/implied_volatility_analysis.md\|Implied volatility analysis]] and [[reports/implied_volatility_review.md\|review]] | historical implied volatility, robustness, corrections |
| [[reports/pricing_model_validation.md\|Pricing validation report]] | numerical validation of the pricing models |
| [[reports/phase2b_dataset_profile.md\|Dataset profile]], [[reports/expiry_calendar_audit.md\|expiry calendar audit]], [[reports/data_foundation_audit.md\|data audit]] | data construction and audits |
| [[docs/methodology.md\|Methodology notes]], [[docs/reproducibility.md\|reproducibility guide]] | implementation conventions; rebuild instructions |

```{=latex}
\FloatBarrier
```

# Derivations {#app:derivations}

**Spot delta from the forward delta.** With $V = D\,w[F N(w d_1) - K N(w d_2)]$, the identity $F\,n(d_1) = K\,n(d_2)$ gives $\partial V/\partial F = D\,w N(w d_1) = D\,\Delta^{\mathrm{fwd}}$, with $\Delta^{\mathrm{fwd}} = N(d_1)$ for calls and $N(d_1) - 1$ for puts. If the carry rate $b = \ln(F/S)/T$ is held fixed, $F = S e^{bT}$ and $\partial F/\partial S = F/S$, so $\partial V/\partial S = D\,(F/S)\,\Delta^{\mathrm{fwd}}$. Writing $b = r - q$ gives $D\,F/S = e^{-qT}$, the Black–Scholes delta $w e^{-qT}N(wd_1)$. If instead the basis $F - S$ is held fixed, $\partial F/\partial S = 1$ and the delta is $D\,\Delta^{\mathrm{fwd}}$.

**Self-financing identity.** Let $B_t = \exp(\int_0^t r_u\,du)$ be the cash-account numéraire and $D_i = 1/B_{t_i}$. A hedge trade exchanges cash and index at the same price, so discounted wealth changes only through price moves, carry and costs:

$$
\tilde\Pi = D_n P_n - P_0 + \sum_{i=0}^{n-1} h_i\,(D_{i+1} S_{i+1} - D_i S_i) + \sum_{i=1}^{n} D_i\,\kappa_i - \sum_{i=0}^{n} D_i\, c_i .
$$ {#eq:identity}

This expression does not use the ledger recursion @eq:cash and served as the independent check in the accounting audit. Each cost is discounted from the date it is paid, so a cost incurred early forgoes interest until the exit.

**Linearity in costs and break-even.** From @eq:identity, $\tilde\Pi(k) = \tilde\Pi(0) - k\,a$ with $a = \sum_i D_i |\delta h_i| S_i$. For strategies $A$ and $B$ on the same paths, with gross discounted P&L $g$, the difference in mean squared P&L is

$$
f(k) = \overline{(g_A - k a_A)^2} - \overline{(g_B - k a_B)^2} = \big(\overline{a_A^2} - \overline{a_B^2}\big)k^2 - 2\big(\overline{g_A a_A} - \overline{g_B a_B}\big)k + \big(\overline{g_A^2} - \overline{g_B^2}\big),
$$ {#eq:breakeven}

where bars denote means over paths. The RMSE break-even is the smallest non-negative root of $f$ at which its sign changes; the variance and mean criteria are treated in the same way, with centred moments and linearly respectively. Linear, degenerate and no-root cases are classified rather than forced.

**Discretisation variance.** Consider a long option hedged with the signed index position $h_t$. Fill $k$ at time $e_k$ sets the hedge decided at the earlier instant $d_k \le e_k$, and the position is held until the next fill, so $h_t = -\Delta(d_k, S_{d_k})$ for $t \in (e_k, e_{k+1}]$. The residual delta of the combined position is

$$
\Delta_t + h_t = \Delta(t, S_t) - \Delta(d_k, S_{d_k}) \approx \Gamma_t\,(S_t - S_{d_k}),
$$ {#eq:residual}

a first-order expansion in the spot that neglects the change of delta with time between $d_k$ and $t$. Assume a Black–Scholes market with constant volatility $\sigma$ known to the hedger, options valued at model prices (so that implied volatility does not change), no costs, and interest effects within an interval ignored. The hedging error accumulates as $\int (\Delta_t + h_t)\,dS_t$, a martingale, so by the Itô isometry its variance is $\int \mathbb{E}[(\Delta_t + h_t)^2 \sigma^2 S_t^2]\,dt$. Using @eq:residual and $\mathbb{E}[(S_t - S_{d_k})^2 \mid S_{d_k}] \approx \sigma^2 S^2 (t - d_k)$ over short intervals, with $\Gamma$ and $S$ approximately constant within an interval,

$$
\operatorname{Var} \approx \sigma^4 \int \mathbb{E}[\Gamma_t^2 S_t^4]\,(t - d_k)\,dt .
$$ {#eq:discvar}

With fills every $\Delta$ and a constant delay $\delta = e_k - d_k$, each interval contributes $\int_{e_k}^{e_k+\Delta} (t - d_k)\,dt = \Delta(\delta + \Delta/2)$, so the variance over a horizon $T$ is proportional to $T(\Delta/2 + \delta)$. In the synthetic market every fill occurs one minute after its decision, giving an intraday SD ratio of $\sqrt{(7.5 + 1)/(30 + 1)} = 0.524$ between 15- and 60-minute rebalancing, slightly above the zero-delay value of 0.5. In historical data the delay ranges from one to five minutes. Overnight steps add a term that intraday rebalancing cannot remove.

# Reproducibility and provenance {#app:provenance}

The holdout was evaluated once, on 2026-12-17, by a command that refuses to run unless an authorisation manifest matches every material code, protocol and reference file, and that refuses to run again once its outputs exist (@tbl:provenance).

: Provenance of the frozen evaluation and its inputs (digests abbreviated; full values in the manifests). {#tbl:provenance}

| Item | Value |
|:------------------------------|:------------------------------------------------------------------------------------|
| Protocol | `reports/phase5_protocol.md`, SHA-256 `{{sha.phase5_protocol}}` |
| Frozen code | commit `d67dd5e469f9` |
| Authorisation commit | commit `1b23872c031f` |
| Reviewer declaration | ChatGPT (AI code and statistical review), 2026-12-17 |
| Final authorisation manifest | `reports/hedging_development_final.json`, SHA-256 `{{sha.hedging_development_final}}` |
| Holdout result | `reports/hedging_holdout.json`, SHA-256 `{{sha.hedging_holdout}}` |
| Development result | `reports/hedging_development.json`, SHA-256 `{{sha.hedging_development}}` |
| Raw archive (Rahul) | SHA-256 `{{sha.raw_rahul}}` |
| Raw archive (Senthil) | SHA-256 `{{sha.raw_senthil}}` |

This report is generated from committed aggregate outputs only, with `PYTHONPATH=src python -m publication.build`. The build verifies the digests of the protocol, the development and holdout results and both manifests before reading any input, and it never loads market data. Numerical tables and most quantitative statements are filled from the saved results. The remaining literal numbers are model or protocol constants, calendar facts, or data-construction counts, and are checked against the stage reports by the publication tests. Rebuild instructions are in [[docs/reproducibility.md|the reproducibility guide]].
