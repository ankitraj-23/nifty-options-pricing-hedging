# Dynamic Delta Hedging of NIFTY Index Options: Rebalancing Frequency, Transaction Costs and Hedging Effectiveness

**Ankit Raj** · Independent research · December 2026

> Markdown edition of [`research_report.pdf`](research_report.pdf). Both editions are generated from [`paper/research_report.src.md`](paper/research_report.src.md) by `python -m publication.build`; every number and table is read from the committed JSON outputs in this directory. Mathematical notation renders on GitHub; equation, figure and table numbers match the PDF.

**Abstract.** How much does more frequent delta rebalancing reduce the risk of a hedged option position, and at what point do transaction costs outweigh the gain? This paper studies the question for NIFTY 50 index options, using one-minute option bars from two vendor archives that cover 2024 and January 2025 to July 2026. Implied volatilities are recovered point in time from put-call parity forwards. Long option positions are then hedged in the spot index under static, daily, hourly, 30-minute and 15-minute schedules, all evaluated on the same paths. The design and replication criteria were frozen before any hedging statistic was computed on a later holdout of 78 trading days, evaluated once. Hourly rebalancing reduced the gross standard deviation of discounted hedging P&L relative to a static hedge in all eight primary at-the-money cells, by 19.7–45.0%. Rebalancing every 30 or 15 minutes changed gross dispersion by at most 1.28 index points relative to the next coarser schedule, and none of these differences was significant after multiplicity adjustment. At hypothetical one-way costs of 5 and 10 basis points, 15-minute rebalancing had a higher net root-mean-square error than 30-minute rebalancing in every cell. The hedge is a theoretical spot-index position, prices are last trades rather than quotes, and only 76.9% of initiated holdout paths could be completed, so all estimates are conditional on paths that survived in the data.

*Keywords:* delta hedging; rebalancing frequency; transaction costs; NIFTY index options; implied volatility; block bootstrap; multiple testing.

## 1 Introduction

A delta hedge replicates an option only in the limit of continuous trading ([Black and Scholes 1973](#ref-black1973); [Merton 1973](#ref-merton1973)). In practice the hedge is adjusted at discrete times. Between adjustments the position carries gamma exposure: when the index moves, the option’s delta drifts away from the hedge set at the last rebalance. The resulting hedging error shrinks as rebalancing becomes more frequent ([Boyle and Emanuel 1980](#ref-boyle1980); [Bertsimas et al. 2000](#ref-bertsimas2000)). Each adjustment, however, trades the hedge instrument, and proportional costs grow with turnover ([Leland 1985](#ref-leland1985); [Toft 1996](#ref-toft1996)). The choice of frequency is therefore a trade-off between residual risk and cost, and where it settles depends on the option, the holding period and the level of costs.

NIFTY 50 index options suit this measurement. Weekly expiries keep many positions near expiry, where gamma is high, and near-money contracts trade often enough for minute-level prices to exist through most of the session, so one option position can be hedged hourly, every 30 minutes and every 15 minutes on identical paths.

Following a contract through time is the main empirical obstacle. The 2025–26 archive records only the ten strikes on either side of the at-the-money strike for the three nearest expiries. A contract that starts at the money leaves the recorded window once the index has moved far enough, and 39.75% of the contracts that expire inside that archive disappear before their last trading day. Missing observations are therefore not random. Paths break most often after large moves, so a backtest that quietly keeps complete paths studies calmer markets than a hedger actually faces. Expiry dates add a second complication: the exchange moved several expiries after listing them, so the settlement date of a contract cannot be read from the weekday or from the date known at entry.

The design follows from these features. Expiries come from the exchange’s official daily contract files; each contract is followed by its settled identity but priced with the expiry known on each trade date; every path that cannot be completed is counted; and implied volatilities use only information available at the hedge decision. The hedging specification and replication criteria were developed on 2024 and 2025–26 data and frozen, and five pre-specified comparisons were then evaluated once on 78 later trading days.

On that holdout, moving from a static hedge to hourly rebalancing reduced the gross standard deviation of hedging P&L in every primary cell, by 5.05–26.39 index points. Thirty-minute rebalancing lowered gross SD relative to hourly in eight of eight cells, and 15-minute relative to 30-minute rebalancing in seven, in each case by at most 1.28 points; none of these differences was significant after Holm adjustment for the eight cells of each comparison. At 5 or 10 basis points per trade, 15-minute rebalancing had a higher net root-mean-square error (RMSE) than 30-minute rebalancing in every cell. With a spot-index hedge and hypothetical costs, the results describe hedging risk, not a tradable strategy. Figure 1 outlines the work from raw data to the holdout evaluation.

![Figure 1](figures/publication/fig_pipeline.png)

*Figure 1. Research pipeline. The top row builds the inputs; the bottom row is the hedging study. The protocol (box 5) was written before any hedging statistic existed, and the holdout (box 8) was evaluated once after reviewer authorisation of a hash-verified manifest.*

## 2 Related literature

**Replication in discrete time.** Black and Scholes ([1973](#ref-black1973)) and Merton ([1973](#ref-merton1973)) show that continuous rebalancing replicates a European option; Black ([1976](#ref-black1976)) writes the price in terms of the forward, the form used here because forwards are implied from option prices. Boyle and Emanuel ([1980](#ref-boyle1980)) derive the distribution of the error from a hedge adjusted at fixed intervals, and Bertsimas et al. ([2000](#ref-bertsimas2000)) show that the error does not vanish at any finite trading frequency, with a standard deviation that scales with the square root of the interval between trades. That scaling provides a benchmark for the simulation engine (Appendix B) and predicts diminishing returns to finer rebalancing, the pattern the data are asked to confirm or reject.

**Costs and frequency.** Proportional costs make continuous rebalancing infinitely expensive. Leland ([1985](#ref-leland1985)) adjusts the hedging volatility for costs, Hodges and Neuberger ([1989](#ref-hodges1989)) treat replication under costs as a utility-maximisation problem, Toft ([1996](#ref-toft1996)) derives the mean–variance trade-off between hedging error and expected cost, and Figlewski ([1989](#ref-figlewski1989)) shows how such frictions widen the range of arbitrage-free prices. The right frequency therefore depends on the cost level and on how risk is penalised. This study does not solve for an optimal policy; it traces dispersion and net RMSE for fixed schedules across a grid of hypothetical costs.

**Volatility inputs.** Index options show a persistent downside skew, documented for S&P 500 options after 1987 ([Rubinstein 1994](#ref-rubinstein1994)); Gatheral ([2006](#ref-gatheral2006)) gives the moneyness and total-variance conventions used to describe it. Fitting the cross-section of prices is not the same as hedging well. Dumas et al. ([1998](#ref-dumas1998)) find that deterministic volatility functions hedge no better than an ad hoc Black–Scholes model, Bakshi et al. ([1997](#ref-bakshi1997)) find that stochastic volatility improves hedging while adding jumps does not, and Hull and White ([2017](#ref-hull2017)) improve on the Black–Scholes delta by allowing for the empirical relation between volatility and the index. The hedge here uses the Black–Scholes delta at the point-in-time implied volatility of the held strike, a standard practitioner baseline: the study varies the rebalancing frequency, not the delta model. Implied volatilities are found by Newton’s method from the starting value of Manaster and Koehler ([1982](#ref-manaster1982)), safeguarded by Brent’s method ([Brent 1973](#ref-brent1973)).

**Numerical methods.** The binomial model of Cox et al. ([1979](#ref-cox1979)) converges at rate $`1/N`$ with an oscillation that depends on the parity of $`N`$ ([Leisen and Reimer 1996](#ref-leisen1996)). Monte Carlo ([Boyle 1977](#ref-boyle1977)) converges at rate $`n^{-1/2}`$, and an in-sample control-variate coefficient introduces an $`O(1/n)`$ bias ([Glasserman 2003](#ref-glasserman2003)). Both serve here only to validate the closed form, together with published values from the QuantLib test suite ([The QuantLib contributors, n.d.](#ref-quantlib)).

**Inference.** Overlapping paths, shared entry dates and near-duplicate call–put pairs violate the independence assumed by the ordinary bootstrap ([Efron 1979](#ref-efron1979)), so dates are resampled in moving blocks ([Künsch 1989](#ref-kunsch1989); [Lahiri 2003](#ref-lahiri2003)). Hedging effectiveness follows the variance-reduction measure of Ederington ([1979](#ref-ederington1979)). Each comparison is made in eight cells at once, so significance is controlled with Holm’s step-down procedure ([Holm 1979](#ref-holm1979)), with the Romano–Wolf procedure, which exploits dependence between test statistics, as a sensitivity ([Romano and Wolf 2005](#ref-romano2005); [White 2000](#ref-white2000)). The tests resample under the null hypothesis, as Hall and Wilson ([1991](#ref-hall1991)) recommend, but do not use the replicate-specific standard errors of a bootstrap-t test (Section 7).

## 3 Data and sample construction

### 3.1 Sources

Two Kaggle archives of NIFTY option minute bars are used, never modified and verified by SHA-256 before and after every build. The *Senthil* archive covers 245 of the 249 trading days of 2024 with full strike chains and NIFTY index minute bars (1,402 expiry-day files). The *Rahul* archive (vendor: Dhan) covers all 387 trading days from 2025-01-01 to 2026-07-24 for the three nearest expiries and the ATM $`\pm`$ 10 strike window, without an index series. Neither contains futures, and because the periods do not overlap, source and period effects cannot be separated.

### 3.2 Expiries and contract identity

The expiry calendar comes from NSE’s official F&O bhavcopies for every date from 2024-01-01 to 2026-08-21 and the circulars that moved expiries after listing, each file recorded with its URL and SHA-256. A contract is identified by its settled expiry, strike and type, never by a vendor’s at-the-money label. Each row carries the *point-in-time* expiry listed on the trade date, used for pricing and contract selection, and the *settled* expiry after any realignment, used only to follow a held contract across days.

### 3.3 Time stamps, spot and cleaning

Bars are labelled by their starting minute (09:15 to 15:29 IST), a convention inferred from the alignment of option and index minute changes, which correlate at 0.866 (Rahul) and 0.868 (Senthil) at lag zero and at most 0.06 at other lags. A bar labelled 09:15 is therefore usable only from 09:16. The Rahul spot is the median vendor spot across contracts traded in each minute, and lies within $`\pm 0.5\%`$ of the parity forward implied by NSE end-of-day prices on every trade date.

Unusable rows are quarantined and counted, never deleted, and raw rows equal canonical plus quarantined rows exactly (Table 1). Rahul quarantine is mostly stale duplicates and rows of another index; Senthil quarantine is conflicting duplicate records on two April 2024 days. Zero-volume bars (12.8% of Rahul and 50.5% of Senthil rows) keep the minute grid intact but are never treated as fresh prices.

**Table 1.** Data reconciliation by source. IV candidates are canonical rows of unexpired contracts in the regular session with positive volume, a non-stale price above the 0.05 tick floor and a valid spot. Reliable implied volatilities are defined in Section 5. 386 contracts (2025 expiries traded in 2024) appear in both sources, so the combined contract count is a union.

|  | Senthil (2024) | Rahul (2025–26) | Combined |
|:---|---:|---:|---:|
| Coverage (trade dates) | 2024-01-01 to 2024-12-31 | 2025-01-01 to 2026-07-24 | 2024-01-01 to 2026-07-24 |
| Trading days in archive | 245 | 387 | 632 |
| Raw minute-bar rows | 55,487,070 | 15,504,535 | 70,991,605 |
| Canonical rows | 55,190,760 | 15,324,047 | 70,514,807 |
| Quarantined rows | 296,310 | 180,488 | 476,798 |
| Rejected (malformed) rows | 0 | 0 | 0 |
| Unique physical contracts | 10,579 | 7,031 | 17,224 |
| IV candidates | 27,143,097 | 13,348,810 | 40,491,907 |
| Reliable implied volatilities | 24,789,990 | 12,803,867 | 37,593,857 |

## 4 Option pricing framework

Prices are in index points per unit of the index. Time to expiry $`T`$ is measured in ACT/365F calendar years to 15:30 IST on the point-in-time expiry date, a modelling convention that treats nights and weekends as volatility time. Rates $`r`$ and $`q`$ are continuously compounded. With forward $`F = Se^{(r-q)T}`$, discount factor $`D = e^{-rT}`$ and $`w = +1`$ for a call and $`-1`$ for a put, the Black–Scholes–Merton price in Black-76 form is

``` math
V = D\,w\left[F\,N(w d_1) - K\,N(w d_2)\right], \qquad d_1 = \frac{\ln(F/K)}{\sigma\sqrt{T}} + \frac{\sigma\sqrt{T}}{2}, \qquad d_2 = d_1 - \sigma\sqrt{T}. \tag{1}
```
Put-call parity, $`C - P = D(F - K)`$, holds by construction. The analytical Greeks are $`\Delta = w e^{-qT} N(w d_1)`$, $`\Gamma = e^{-qT} n(d_1)/(S\sigma\sqrt{T})`$, vega $`= S e^{-qT} n(d_1)\sqrt{T}`$, $`\rho = wKTe^{-rT}N(wd_2)`$ and

``` math
\Theta = -\frac{S e^{-qT} n(d_1)\,\sigma}{2\sqrt{T}} - w\,r K e^{-rT} N(w d_2) + w\,q S e^{-qT} N(w d_1), \tag{2}
```
with theta per year and vega and rho per unit of volatility and rate. Limiting cases ($`T = 0`$, $`\sigma = 0`$) are handled explicitly and invalid inputs raise errors rather than being clipped. The Cox–Ross–Rubinstein tree and an exact-sampling Monte Carlo estimator with antithetic and control variates (the control $`e^{-rT}S_T`$ has known mean $`Se^{-qT}`$) serve as independent checks. The closed form is validated against published values, payoff quadrature, a 50-digit evaluation and the parity and partial-differential-equation identities. Agreement among these methods measures numerical error under shared assumptions; it says nothing about how well Black–Scholes prices NIFTY options.

## 5 Implied volatility methodology

**Rates.** Reserve Bank of India 91-, 182- and 364-day Treasury-bill auction cut-offs give continuously compounded zero rates, each used only from the day after its release and flat at the 91-day rate below 91 days. Because forwards are implied from parity, the rate barely matters: a 100 bp parallel shift moves reliable implied volatilities by a median of 0.0015 (Senthil) and 0.0024 (Rahul) volatility points.

**Forwards.** Calls and puts traded in the same minute at a common strike give $`F_K = K + (C - P)/D`$. An option at strike $`K`$ uses the median of $`F_{K'}`$ over the five nearest matched strikes *excluding $`K`$*, so no option enters its own forward; at least two pairs within a 0.2% range are required. No forward is carried from another minute. The implied yield $`q = r - \ln(F/S)/T`$ therefore mixes dividends, any funding wedge between the options market and Treasury bills, and asynchronous last trades; at a one-day maturity a one-basis-point error in $`F/S`$ moves it by 3.65 percentage points, and without futures it cannot be validated.

**Inversion and reliability.** The implied volatility solves (1) for the row’s $`F`$, $`D`$ and $`T`$; prices outside the no-arbitrage bounds are classified rather than solved. Two rules decide whether a solution is reliable. Prices sit on a 0.05-point tick, so the implied volatilities at the observed price minus and plus half a tick are computed by re-inversion, and the *full width* between them must not exceed one volatility point; low-vega options fail this test. The forward’s own uncertainty must also move volatility by no more than one point, measured as $`D\,|\Delta^{\mathrm{fwd}}|\,\delta F/\text{vega}`$, with $`\delta F`$ half the cross-strike forward range and at least one tick. Every other outcome receives a recorded status (Table 3).

**Summaries.** Day-level statistics use 14:30–14:59 IST medians. The 25-delta risk reversal is the call minus put implied volatility at forward deltas of $`\pm 0.25`$, interpolated without extrapolation; negative values indicate a downside skew. Volatility regimes use lagged measures with expanding-window terciles, so no classification uses same-day or later information.

## 6 Dynamic delta hedging methodology

### 6.1 Positions and schedules

Each path holds one long option on one unit of the index, hedged with a fractional position in the spot index at the observed minute spot (short for a call, long for a put). Without futures prices the hedge is theoretical: basis, roll, margin and lot sizes are outside the model.

On every trading day, for each expiry rank $`r \in \{1, 2, 3\}`$ (the $`r`$-th nearest point-in-time expiry), each type and each moneyness level, one contract is selected from the bar labelled 09:15, at the 09:16 decision. At the money (ATM) means the strike nearest the spot; out of and in the money (OTM, ITM) mean the strikes nearest $`S(1 \pm 1\%)`$ on the appropriate side. Paths last $`H \in \{1, 2, 3, 5\}`$ trading days, shortened to the contract’s expiry day when that comes first, which is known at entry. Six strategies run on each path: unhedged, static (entry hedge only), daily (the grid bar labelled 15:15), and 60-, 30- and 15-minute grids anchored at the 09:15 bar; Section 6.2 gives the corresponding decision and fill times. For one-day paths the daily schedule coincides with the static one. The four horizons of one entry share the same position and early days, so path configurations are not independent trades.

### 6.2 Information and execution timing

The timing convention separates four instants (Figure 2). A bar labelled $`g`$ covers the minute that starts at $`g`$. Its close, its volume and the spot recorded with it become available at the end of that minute. The hedge decision for grid bar $`g`$ is taken at that instant, $`\tau_g`$. The decision may use reliable implied-volatility rows available by $`\tau_g`$ and at most 15 minutes old, together with the spot of bar $`g`$. The volatility comes from the out-of-the-money leg at the held strike, otherwise from the held contract. The trade is filled at the close of the first of the next five bars that has a valid spot; option trades also require a traded, non-stale option bar. The earliest fill is therefore one minute after $`\tau_g`$ and the latest five minutes after it. For the entry bar labelled 09:15 the decision is at 09:16 and the fill between 09:17 and 09:21 IST. The planned exit uses the bar labelled 15:15 in the same way, with fills between 15:17 and 15:21. If no eligible implied volatility, spot or fill exists, the rebalance is missed and the previous hedge is kept. Nothing is forward-filled.

![Figure 2](figures/publication/fig_timeline.png)

*Figure 2. Decision, information and execution timing for a rebalance at grid bar $`g`$. Bars are labelled by their starting minute, so bar $`g`$ is complete at the decision instant $`\tau_g`$; fills occur at the close of one of the next five bars.*

### 6.3 Hedge ratio

With the selected row’s $`\sigma`$, $`F`$, $`D`$, $`T`$ and spot $`S`$, the held option’s undiscounted forward delta $`\Delta^{\mathrm{fwd}} = N(d_1)`$ (call) or $`N(d_1) - 1`$ (put) is recomputed, and the signed hedge quantity is

``` math
h_g = -\Delta^{S}, \qquad \Delta^{S} = D\,\frac{F}{S}\,\Delta^{\mathrm{fwd}} . \tag{3}
```
Under a fixed carry rate this equals the Black–Scholes delta with $`q = r - \ln(F/S)/T`$ (Appendix B); the additive-basis alternative $`D\,\Delta^{\mathrm{fwd}}`$ and a delta updated to the decision instant are sensitivities.

### 6.4 Self-financing accounting

Let fills $`i = 0, \ldots, n`$ occur at times $`t_i`$ with spot $`S_i`$ and signed hedge $`h_i`$ after the trade, with $`h_{-1} = 0`$ and $`h_n = 0`$, and let $`\delta h_i = h_i - h_{i-1}`$. Fill 0 buys the option at $`P_0`$ and fill $`n`$ sells it at $`P_n`$. With zero initial wealth, a one-way cost rate $`k`$ on traded notional and the 91-day Treasury-bill rate $`r_i`$ known on the day each accrual interval starts,

``` math
C_0 = -P_0 - \delta h_0 S_0 - c_0, \qquad C_i = C_{i-1}\,e^{r_{i-1}(t_i - t_{i-1})} + \kappa_i - \delta h_i S_i - c_i, \qquad c_i = k\,|\delta h_i|\,S_i , \tag{4}
```
with $`P_n`$ credited at the final fill. Positive and negative balances accrue at the same rate, overnight and over weekends. The index pays no dividends in the baseline ($`\kappa_i = 0`$); in an implied-carry sensitivity the hedge earns $`\kappa_i = h_{i-1} q_{i-1} S_{i-1}(t_i - t_{i-1})`$. Terminal P&L is $`\Pi = C_n`$, discounted to entry as $`\tilde\Pi = \Pi\exp(-\sum_j r_j \Delta t_j)`$. It decomposes exactly as

``` math
\Pi = (P_n - P_0) + \sum_{i=0}^{n-1} h_i (S_{i+1} - S_i) + \sum_i \kappa_i + \Phi - \sum_i c_i G_i, \qquad G_i = \exp\Big(\sum_{j \ge i} r_j \Delta t_j\Big), \tag{5}
```
where $`\Phi`$ is interest on the non-cost cash flows. Because $`\Pi`$ is linear in $`k`$, $`\tilde\Pi(k) = \tilde\Pi(0) - k\,A`$ with $`A = e^{-\sum_j r_j \Delta t_j}\sum_i |\delta h_i| S_i G_i`$, so one zero-cost run yields every cost scenario exactly. Hedge costs of 0, 0.5, 1, 2, 5 and 10 basis points one way, including the initial trade and the final unwind, are scenarios rather than calibrated charges. Option costs are zero in the baseline, so that cost differences reflect only the hedging frequency.

### 6.5 Completion and attrition

A path is *initiated* when an eligible implied volatility exists at entry and the entry fills, *completed* when the exit fills and *broken* otherwise. Broken paths have no P&L, because no exit price is invented. Every completed path is used by all six strategies, so strategy comparisons are matched by construction.

## 7 Statistical methodology

### 7.1 Metrics

For a cell (source, horizon, type and moneyness) with completed paths $`p = 1, \ldots, n`$ and discounted P&L $`x_p`$, the primary metric is the sample standard deviation of $`x_p`$ without costs, called gross SD. Net $`\mathrm{RMSE} = (n^{-1}\sum_p x_p^2)^{1/2}`$ measures dispersion about zero and so also penalises the mean, including the drag that costs create. Hedging effectiveness ([Ederington 1979](#ref-ederington1979)) is

``` math
\mathrm{HE} = 1 - \frac{\operatorname{Var}(x^{\mathrm{hedged}})}{\operatorname{Var}(x^{\mathrm{unhedged}})} \tag{6}
```
on the same paths. It is a variance reduction: an HE of 0.94 corresponds to an SD reduction of $`1 - \sqrt{0.06} = 75.5\%`$. The break-even cost between two schedules is the smallest one-way rate at which the finer schedule’s net RMSE reaches the coarser one’s; because $`x_p`$ is linear in the cost rate, it is the root of a quadratic (Appendix B).

### 7.2 Bootstrap tests

Inference resamples the distinct entry dates of a cell in moving blocks ([Künsch 1989](#ref-kunsch1989); [Lahiri 2003](#ref-lahiri2003)). A replicate reweights each path by the number of times its date is drawn, and every strategy is recomputed with the same weights, so comparisons remain paired. All cells in a family share the same date draws, preserving their dependence; calls and puts at one strike are close to replicas once hedged (correlations of hedged P&L of 0.40–0.85 in the development headline cells).

For a cell with observed difference $`\hat D = m(\text{finer}) - m(\text{coarser})`$ and replicates $`\hat D^*_b`$, let $`s`$ be the standard deviation of the replicates. The statistics are $`T = \hat D/s`$ and $`T^*_b = (\hat D^*_b - \hat D)/s`$, and

``` math
p = \frac{1 + \#\{b : |T^*_b| \ge |T|\}}{B_{\mathrm{valid}} + 1}. \tag{7}
```
Each cell is thus tested with a two-sided, null-centred moving-block bootstrap test: the replicates are centred on the estimate, so the reference distribution satisfies the null hypothesis, as Hall and Wilson ([1991](#ref-hall1991)) recommend. Because the same $`s`$ scales $`T`$ and every $`T^*_b`$, the marginal $`p`$-value equals the share of replicates with $`|\hat D^*_b - \hat D| \ge |\hat D|`$; no standard error is re-estimated within replicates, as a bootstrap-t test would require. The protocol describes these statistics as studentised. The common scale does matter in the Romano–Wolf step-down procedure, which compares the maximum of the scaled statistics across cells and so puts cells with different variability on the same footing. These tests are distinct from the percentile confidence intervals reported alongside them, which are the 2.5% and 97.5% quantiles of the uncentred replicates $`\hat D^*_b`$. Holm’s adjustment is applied within each family of eight, with Romano–Wolf as a sensitivity. Cells with fewer than 30 paths, too few distinct dates or a degenerate bootstrap spread receive $`p = 1`$ and stay in the family. Percentile intervals are reported unadjusted, so an interval that excludes zero can coexist with a Holm-adjusted $`p`$ above 0.05.

### 7.3 Development and holdout samples

The *development sample* comprises Senthil 2024 and Rahul trade dates before 2026-04-01; the hedging design, cost grid, metrics and statistical procedures were set there. Its multiplicity families of 48 cells (two sources, four horizons, two types, three moneyness levels) were added during a methodological review, after the development results had been seen.

The *holdout* comprises Rahul trade dates from 2026-04-01 to 2026-07-24. It was not untouched before evaluation. Its rows were processed and inspected for data quality during the implied-volatility work, and two of the twelve days used to calibrate the 0.2% forward-dispersion threshold fell in the holdout; the threshold was later re-checked on development days alone and the decision did not change. No hedging P&L or other economic statistic had been computed on the holdout when the hedging methodology and replication criteria were frozen. The protocol defines five primary families, each consisting of the same eight Rahul ATM cells (four horizons, calls and puts, expiry ranks pooled): gross SD for 60 minutes minus static, 30 minus 60 minutes, and 15 minus 30 minutes, and net RMSE for 15 minus 30 minutes at 5 and at 10 bp. Each family uses $`B = 10{,}000`$, block length 10 (sensitivities 5 and 20) and Holm adjustment within the family. A development finding is *replicated* if the holdout estimate has the development sign in at least six of eight cells and at least four are Holm-significant in that direction, *contradicted* if at least four are significant in the opposite direction, and *inconclusive* otherwise. Because development families contain 48 cells and holdout families eight, replication is scored cell by cell rather than by comparing significance counts.

## 8 Pricing and numerical validation

The pricing experiments use labelled synthetic inputs ($`S = 24{,}000`$, $`r = 6.5\%`$, $`q = 1.2\%`$) and a grid of 250 contracts with maturities of 1 to 90 days and volatilities of 10% to 40%. Table 2 summarises the evidence; the full study is in [the pricing validation report](pricing_model_validation.md).

**Table 2.** Numerical validation of the pricing engine on synthetic inputs. These are numerical errors under shared model assumptions, not measures of empirical pricing accuracy.

| Check | Result |
|:---|:---|
| Published values (QuantLib test suite), 54 values to four decimals | 52 within half a unit of the last digit; all 54 within the suite’s $`10^{-4}`$ tolerance; the two exceptions are published one unit high |
| Payoff quadrature, 250 contracts | maximum absolute difference $`5.7 \times 10^{-12}`$ points |
| 50-digit reference, 600 contracts | maximum relative error $`7.8 \times 10^{-12}`$ (price), $`3.4 \times 10^{-14}`$ (Greeks) |
| Put-call parity and no-arbitrage bounds | maximum residual $`4.3 \times 10^{-12}`$ points; 0 violations |
| CRR tree, RMSE over the grid | 1.05, 0.201 and 0.0548 points at $`N`$ = 100, 500 and 2,000 |
| Monte Carlo, ATM 30-day call, $`n = 10^6`$ | RMSE 0.61 (standard), 0.46 (antithetic), 0.29 (control variate) points |
| Interval coverage | 95.0–95.3% with at least 1,000 expected informative paths; 83–92% with fewer than 100 |
| In-sample control-variate bias (paired with the exact-coefficient estimator) | up to 13.4% of one run’s SD at $`n = 100`$ and 4.2% at $`n \ge 1{,}000`$; direct mean-error estimate 13.0% and 4.5% |
| Throughput (single process, i7-13620H) | 13.1 M prices/s; 5.4 M prices with five Greeks/s |

Agreement with the full-precision references is at the level of float64 rounding. The published values are a different check, being rounded to four decimals; the two that miss by slightly more than half a unit are shown by quadrature to have been rounded up in the source. At the money the tree’s error changes sign with the parity of $`N`$ (390 of 390 consecutive steps; Figure 3), as Leisen and Reimer ([1996](#ref-leisen1996)) describe. Monte Carlo interval coverage, judged with Wilson intervals ([Wilson 1927](#ref-wilson1927)), is close to nominal only when enough paths finish in the money. The control variate beats antithetic sampling on 24 of 30 subset contracts, with variance-reduction factors of 3.2–5.7 at the money (Figure 4).

![Figure 3](figures/publication/fig_crr.png)

*Figure 3. Cox–Ross–Rubinstein convergence. Left: signed error for an ATM 30-day call by number of steps. Right: maximum, median and root-mean-square absolute error over 30 subset contracts on logarithmic axes, with a slope $`-1`$ reference.*

![Figure 4](figures/publication/fig_vr.png)

*Figure 4. Monte Carlo variance-reduction factors relative to standard sampling at $`n = 100{,}000`$ (200 seeds per contract), by moneyness, maturity and method.*

## 9 Historical implied volatility

Of 40,491,907 candidate rows, 4,320 expiry-day 15:29 bars have zero maturity, and 37,593,857 of the remaining 40,487,587 (92.9%) yield a reliable implied volatility (Table 3). The statuses reconcile exactly with the candidate count, and a synthetic test of 38,016 cases recovers the true volatility to within $`1.5 \times 10^{-7}`$ wherever the solver converges.

**Table 3.** Final implied-volatility status of every candidate row (configuration digest 25ddfcd745ff1d52).

| Final status | Senthil | Rahul | Combined |
|:---|---:|---:|---:|
| Zero maturity ($`T=0`$) | 2,482 | 1,838 | 4,320 |
| No parity forward | 803,900 | 137,208 | 941,108 |
| Dispersed forward (spread \> 0.2%) | 45,610 | 616 | 46,226 |
| Below no-arbitrage lower bound | 392,689 | 83,954 | 476,643 |
| Above upper bound | 0 | 0 | 0 |
| Outside solver bracket | 2,615 | 3 | 2,618 |
| Not converged | 0 | 0 | 0 |
| Vega too small | 9 | 22 | 31 |
| Poorly identified (half-tick width \> 1 vol pt) | 791,295 | 81,903 | 873,198 |
| Forward-sensitive (forward-induced error \> 1 vol pt) | 314,507 | 239,399 | 553,906 |
| **Reliable** | 24,789,990 | 12,803,867 | 37,593,857 |
| Total (= IV candidates) | 27,143,097 | 13,348,810 | 40,491,907 |

The most stable regularity in the implied volatilities is a downside skew (Figure 5). The 25-delta risk reversal is negative on 91–100% of trade days in each Senthil maturity bucket from 2 to 90 days, and on 87–100% of days in each Rahul bucket from 2 to 30 days; Rahul’s strike window contains too few longer-dated observations to estimate it beyond 30 days. All 56 of 56 robustness intervals in those buckets lie below zero. Its size differs, −2.39 to −1.56 volatility points in Senthil 2024 against −1.22 to −0.97 in Rahul 2025–26, and source and period cannot be separated.

![Figure 5](figures/publication/fig_skew.png)

*Figure 5. ATM implied volatility and 25-delta risk reversal for the nearest expiry with 5–9 calendar days to expiry (14:30–14:59 IST medians), development period only. Negative risk reversals indicate a downside skew.*

The term-structure evidence is weaker: with regimes classified by lagged volatility, the front of the ATM term structure is significantly more inverted after volatile periods in 9 of 9 slope definitions for Rahul but only 3 of 12 for Senthil.

Two patterns reflect the calendar-time convention. Front-expiry ATM implied volatility falls between morning and close on 84% (Senthil) and 81% (Rahul) of days, by −7.7% and −6.4% on average; a trading-time clock would predict a larger fall, so the convention explains the sign but not necessarily all of the drift. The expiry-day collapse of the expiring contract’s volatility (−56% in Senthil) is not a clock effect, and its cause is unresolved.

For Rahul the implied yield is negative (−1.76% at 10–20 days, with intervals below zero at 2–20 days), plausibly because the options market’s financing rate exceeded the Treasury-bill cut-off in 2025–26, which cannot be verified without futures. Rahul’s vendor implied volatilities imply expiry instants shifted by a constant 8.5 hours from August 2025 and 5.5 hours from December 2025, and are never substituted for the recovered values. Butterfly-spread violations beyond price rounding fall from 17.6% (Senthil) and 7.3% (Rahul) of eligible triples to 4.9% and 0.5% under the strictest liquidity and synchronisation filters. That pattern is consistent with asynchronous last trades in thin legs, and no surface here is claimed to be arbitrage-free.

## 10 Development hedging results

Table 4 reconciles every configuration from potential entries to completed paths. Under the baseline exit rule, 14,498 Senthil and 18,288 Rahul configurations completed (32,786 in all), with completion rates of 97.6% and 85.6%. The gap reflects Rahul’s narrow strike window.

**Table 4.** Sample reconciliation under the baseline exit rule. Each trading day has 72 potential configurations (three expiry ranks, two types, three moneyness levels, four horizons). Counts are configurations, not independent trades.

| Step (baseline exit rule) | Senthil development | Rahul development | Rahul holdout |
|:---|---:|---:|---:|
| Potential configurations | 17,928 | 22,248 | 5,616 |
| No contract selected | 288 | 144 | 120 |
| Contract selected | 17,640 | 22,104 | 5,496 |
| Excluded: crosses holdout boundary | 0 | 47 | 0 |
| Excluded: ends after sample end | 120 | 0 | 120 |
| Not initiated | 2,665 | 684 | 312 |
| Initiated | 14,855 | 21,373 | 5,064 |
| Broken (P&L unidentified) | 357 | 3,085 | 1,168 |
| Completed | 14,498 | 18,288 | 3,896 |
| of which shortened by expiry | 2,153 | 2,521 | 592 |
| of which clean (no missed 15-min rebalance) | 12,635 | 15,327 | 2,741 |
| Completed / initiated | 97.6% | 85.6% | 76.9% |

In all 16 ATM development cells, hourly rebalancing lowers gross SD relative to a static or daily hedge (Table 5). Beyond hourly the gains are small and uneven, and in the Rahul five-day cells the 15-minute SD exceeds the 30-minute SD. After Holm adjustment over 48 cells (Table 6), static-to-hourly reductions are significant in 46, the 60-to-30-minute reduction in 0 (against 19 unadjusted intervals excluding zero), and the 15-minute cost penalty relative to 30 minutes in 26 cells at 5 bp and 48 at 10 bp. Headline-cell break-even costs are 1.4–4.0 bp for 15 against 30 minutes and 1.3–6.3 bp for 30 against 60 minutes.

**Table 5.** Development gross SD of discounted P&L (index points per option unit) by strategy for the ATM cells, and hedging effectiveness of 15-minute rebalancing. For $`H = 1`$ the daily schedule equals the static one.

| Cell          | $`n`$ | Unhedged | Static | Daily | 60 min | 30 min | 15 min | HE 15 min |
|:--------------|------:|---------:|-------:|------:|-------:|-------:|-------:|----------:|
| Senthil H1 CE |   655 |     82.3 |   30.6 |  30.6 |   25.4 |   23.6 |   22.9 |     0.923 |
| Senthil H1 PE |   626 |     84.2 |   34.1 |  34.1 |   27.5 |   25.5 |   25.1 |     0.911 |
| Senthil H2 CE |   635 |    122.5 |   52.4 |  47.7 |   34.5 |   32.4 |   32.1 |     0.931 |
| Senthil H2 PE |   612 |    130.8 |   55.1 |  52.9 |   38.5 |   36.3 |   36.9 |     0.920 |
| Senthil H3 CE |   628 |    148.5 |   69.6 |  56.5 |   40.0 |   37.0 |   36.6 |     0.939 |
| Senthil H3 PE |   609 |    161.1 |   68.8 |  61.4 |   42.7 |   39.6 |   40.5 |     0.937 |
| Senthil H5 CE |   629 |    188.9 |   99.7 |  68.2 |   46.2 |   43.0 |   42.4 |     0.950 |
| Senthil H5 PE |   607 |    210.5 |   95.4 |  69.7 |   47.4 |   43.8 |   43.2 |     0.958 |
| Rahul H1 CE   |   873 |     76.4 |   29.4 |  29.4 |   23.0 |   22.2 |   22.1 |     0.916 |
| Rahul H1 PE   |   873 |     66.8 |   27.3 |  27.3 |   21.4 |   21.0 |   20.8 |     0.903 |
| Rahul H2 CE   |   814 |    110.3 |   42.2 |  38.3 |   29.5 |   29.4 |   29.5 |     0.929 |
| Rahul H2 PE   |   817 |     99.0 |   39.3 |  35.4 |   27.4 |   27.2 |   27.5 |     0.923 |
| Rahul H3 CE   |   801 |    129.8 |   53.6 |  49.3 |   35.9 |   35.8 |   37.0 |     0.919 |
| Rahul H3 PE   |   805 |    118.0 |   49.6 |  45.6 |   33.7 |   33.6 |   35.1 |     0.912 |
| Rahul H5 CE   |   753 |    147.4 |   64.4 |  59.2 |   43.4 |   42.7 |   46.6 |     0.900 |
| Rahul H5 PE   |   750 |    130.0 |   60.7 |  56.9 |   42.0 |   41.5 |   46.0 |     0.875 |

**Table 6.** Development multiplicity-adjusted inference (48 cells per family; block 10; $`B = 10{,}000`$). Entries count cells in which the finer schedule is significantly lower / higher. “SD: 60 $`-`$ static” is gross SD at 60 minutes minus static; “RMSE 5 bp: 15 $`-`$ 30” is net RMSE at 5 bp, 15 minus 30 minutes.

| Family | Cells | Finer lower | CI excl. 0 | Holm | Romano–Wolf | Holm, block 5 | Holm, block 20 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| SD: 60 $`-`$ static | 48 | 48 | 47 / 0 | 46 / 0 | 46 / 0 | 46 / 0 | 47 / 0 |
| SD: 30 $`-`$ 60 | 48 | 42 | 19 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 |
| SD: 15 $`-`$ 30 | 48 | 20 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| RMSE 5 bp: 15 $`-`$ 30 | 48 | 0 | 0 / 35 | 0 / 26 | 0 / 28 | 0 / 28 | 0 / 26 |
| RMSE 10 bp: 15 $`-`$ 30 | 48 | 0 | 0 / 48 | 0 / 48 | 0 / 48 | 0 / 48 | 0 / 48 |
| SD: 60 $`-`$ daily | 36 | 36 | 36 / 0 | 36 / 0 | 36 / 0 | 36 / 0 | 36 / 0 |

Several development diagnostics bear on the holdout results. An exact decomposition of hedged P&L by 15-minute segment attributes about 106% of the excess 15-minute variance in the Rahul five-day ATM cells to the 6 or 7 positions held through the 2026-02-01 Union Budget session, through intraday re-hedging rather than the overnight gap. The same decomposition assigns 33–55% of five-day hedged variance to changes in implied volatility and 17–41% to overnight segments, components that more frequent delta trading cannot remove. These are development-sample measurements and were not repeated on the holdout. On a simulated Black–Scholes market, the engine’s schedule implies an intraday SD ratio of 0.524 between 15- and 60-minute hedging; three seeds give 0.524, 0.530, 0.519 (Appendix B). Independent recomputations of the accounting agree with the engine to within $`1.0 \times 10^{-10}`$ points over 42,360 ledgers and $`1.3 \times 10^{-10}`$ points on 127 paths rebuilt from raw rows. Reweighting for survivorship on entry-time variables changes the 15-minute SD by at most 1%; a diagnostic reweighting on the realised move changes it by up to 10%.

## 11 Out-of-sample evaluation

### 11.1 Sample

The holdout covers 78 trading days. Of 5,064 initiated baseline configurations, 3,896 completed (76.9%) and 1,168 broke, against 85.6% completion in Rahul development (Table 4). The eight primary cells contain 1,732 initiated and 1,408 completed configurations (161–202 per cell) from at most 77 entry dates, or about eight non-overlapping ten-day windows, so path counts overstate the effective information. Missed 15-minute rebalances rose to 7.24% of scheduled decisions from 3.24% in development, almost all for lack of an implied volatility within 15 minutes.

### 11.2 Primary comparisons

Table 7, Figure 6 and Figure 7 report the five families; per-cell estimates are in Appendix A.

**Table 7.** Holdout primary families: eight Rahul ATM cells each; block 10; $`B = 10{,}000`$; Holm and Romano–Wolf within family. Differences are finer minus coarser in index points per option unit; “SD” is gross SD and “RMSE 5 bp” is net RMSE at 5 bp.

| Family (finer $`-`$ coarser) | Holdout differences (points) | Sign agrees | Holm, dev. direction | Holm, opposite | Romano–Wolf | Classification |
|:---|---:|---:|---:|---:|---:|:---|
| SD: 60 $`-`$ static | −26.39 to −5.05 | 8/8 | 8/8 | 0/8 | 8/8 | Replicated |
| SD: 30 $`-`$ 60 | −1.28 to −0.31 | 8/8 | 0/8 | 0/8 | 0/8 | Inconclusive |
| SD: 15 $`-`$ 30 | −1.01 to +0.05 | 3/8 | 0/8 | 0/8 | 0/8 | Inconclusive |
| RMSE 5 bp: 15 $`-`$ 30 | +0.75 to +5.97 | 8/8 | 8/8 | 0/8 | 8/8 | Replicated |
| RMSE 10 bp: 15 $`-`$ 30 | +3.17 to +13.59 | 8/8 | 8/8 | 0/8 | 8/8 | Replicated |

Hourly rebalancing lowered gross SD relative to the *static* hedge in all eight cells, every difference Holm-significant: 5.05–26.39 index points, or 19.7–45.0% of the static SD. Hourly against daily rebalancing was not a primary family, although its unadjusted intervals lie below zero in all six multi-day cells.

Once costs are included the finest schedule is penalised: at 5 and at 10 bp, 15-minute rebalancing had a significantly higher net RMSE than 30-minute rebalancing in all eight cells, by +0.75 to +5.97 and +3.17 to +13.59 points.

The two comparisons between intraday schedules are inconclusive. Thirty-minute rebalancing had the lower gross SD in all eight cells, as in development, by −1.28 to −0.31 points. Unadjusted intervals exclude zero in 3 cells, but none survives the Holm adjustment. For 15 against 30 minutes the development pattern, a higher 15-minute SD at horizons of two to five days, did not recur: the holdout differences range from −1.01 to +0.05 points, agree with the development direction in 3/8 cells, and none is significant in either direction. No family was contradicted.

![Figure 6](figures/publication/fig_effects_sd.png)

*Figure 6. Holdout gross-SD families: differences (finer minus coarser) with unadjusted 95% paired moving-block bootstrap intervals; filled markers are Holm-significant. Grey diamonds show the matching Rahul development estimates.*

![Figure 7](figures/publication/fig_effects_rmse.png)

*Figure 7. Holdout net-RMSE families: 15-minute minus 30-minute net RMSE at 5 and 10 bp one-way hypothetical hedge costs, with unadjusted 95% intervals.*

### 11.3 Economic magnitudes

Holdout hedging effectiveness is 0.752–0.863 for the static hedge and 0.902–0.943 at hourly or finer frequency, equivalent to SD reductions of 68.8–76.1% (Rahul development: 0.875–0.929; Figure 8).

![Figure 8](figures/publication/fig_sd_frequency.png)

*Figure 8. Gross SD of discounted P&L by rebalancing strategy for the eight primary cells, holdout (solid) and Rahul development (dashed).*

The five-day ATM call cell (162 completed paths) illustrates what these figures mean in index points; it illustrates the pre-specified evidence and does not replace it. Unhedged, the discounted P&L has an SD of 125.7 points. A static hedge cuts this to 58.7 and hourly rebalancing to 32.3. Halving the interval to 30 minutes and again to 15 minutes lowers it only to 31.0 and 30.0. Costs reverse the ranking among the intraday schedules. At 5 bp, net RMSE is 62.0 points at 60 minutes, 64.1 at 30 minutes and 69.3 at 15 minutes (static: 88.4). The 15-minute hedge trades about 94 times per path against 26 for the hourly hedge, and its mean discounted cost at 5 bp is 35.4 points against 24.8.

A lower SD can therefore come with a higher RMSE: costs shift the whole P&L distribution downwards, which SD ignores and RMSE, measured about zero, includes. The same distinction explains how dispersion can fall while the average outcome stays negative. Before costs, the mean discounted P&L in this cell is −63.8 points unhedged, −53.9 under a static hedge and between −26.7 and −24.8 for the intraday hedges. A delta hedge removes directional exposure but not exposure to time decay or implied-volatility changes; the holdout outputs do not decompose the mean by source, so the cause of the negative average is not identified, and it says nothing about the profitability of a tradable strategy.

Net of costs the ordering depends on the cost level (Figure 9); at 5 bp the hourly schedule has the lowest point net RMSE among hedged strategies in all eight cells, though this was not a tested hypothesis. Break-even costs (Table 8) are well identified for hourly against static hedging (8.77–15.37 bp) but poorly identified for 30 against 60 minutes and for 15 against 30 minutes (8/8 and 8/8 cells). With break-evens that vary by cell and cannot be located precisely, the results do not identify a universally optimal frequency.

![Figure 9](figures/publication/fig_rmse_cost.png)

*Figure 9. Holdout net RMSE against the one-way hypothetical hedge cost for the eight primary cells. Points are the six cost scenarios; lines only join them.*

**Table 8.** Holdout RMSE break-even costs (one-way bp on hedge notional) with paired block-bootstrap 95% intervals (2,000 replicates). † marks a poorly identified interval (lower end 0, unbounded upper end, or upper/lower ratio above 3). “Dev.” is the development point value; “none” means the finer schedule was not better even at zero cost.

| Cell | 15 vs 30 | 95% CI | Dev. | 30 vs 60 | 95% CI | Dev. | 60 vs static | 95% CI | Dev. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 CE | 3.41 | \[1.23, 4.88\]† | 1.41 | 2.76 | \[0.00, 5.65\]† | 3.68 | 9.28 | \[5.83, 11.99\] | 10.73 |
| H1 PE | 0.39 | \[0.00, 2.25\]† | 1.78 | 3.29 | \[0.60, 6.05\]† | 2.60 | 8.77 | \[4.18, 11.78\] | 9.49 |
| H2 CE | 2.24 | \[0.72, 3.43\]† | 0.49 | 2.84 | \[0.00, 5.10\]† | 0.80 | 10.95 | \[7.33, 14.15\] | 10.09 |
| H2 PE | 0.77 | \[0.00, 2.32\]† | none | 2.53 | \[0.64, 4.96\]† | 0.76 | 10.52 | \[7.29, 14.34\] | 9.42 |
| H3 CE | 1.39 | \[0.16, 2.70\]† | none | 2.30 | \[0.00, 4.06\]† | 0.58 | 13.46 | \[9.67, 17.11\] | 10.93 |
| H3 PE | 0.31 | \[0.00, 1.93\]† | none | 2.32 | \[0.21, 4.48\]† | 0.60 | 14.13 | \[10.25, 19.01\] | 9.83 |
| H5 CE | 1.14 | \[0.31, 2.00\]† | none | 2.45 | \[0.00, 4.32\]† | 1.28 | 14.63 | \[11.22, 17.02\] | 11.29 |
| H5 PE | 0.64 | \[0.00, 1.49\]† | none | 2.31 | \[0.00, 4.09\]† | 1.29 | 15.37 | \[11.83, 17.86\] | 10.44 |

### 11.4 Differences from development

The direction of the replicated findings held, but magnitudes moved with the period: the static-to-hourly reduction was larger at five days and smaller at two, the mean P&L of hedged long puts was more negative at every horizon, completion fell and missed rebalances roughly doubled. The holdout aggregates do not identify the causes.

## 12 Robustness and sensitivity

**Block length.** Replication is scored at block length 10. At blocks of 5 and 20 days the replicated families keep all eight cells significant. One 30-against-60-minute cell becomes Holm-significant at block length 20, which leaves the classification unchanged (Table 9).

**Table 9.** Block-length sensitivity of the holdout primary families: Holm-significant cells with the finer schedule lower / higher, and the Romano–Wolf count.

| Family (finer $`-`$ coarser) |      Block 5 | Block 10 (primary) |     Block 20 |
|:-----------------------------|-------------:|-------------------:|-------------:|
| SD: 60 $`-`$ static          | 8 / 0 (RW 8) |       8 / 0 (RW 8) | 8 / 0 (RW 8) |
| SD: 30 $`-`$ 60              | 0 / 0 (RW 0) |       0 / 0 (RW 0) | 1 / 0 (RW 1) |
| SD: 15 $`-`$ 30              | 0 / 0 (RW 0) |       0 / 0 (RW 0) | 0 / 0 (RW 1) |
| RMSE 5 bp: 15 $`-`$ 30       | 0 / 8 (RW 8) |       0 / 8 (RW 8) | 0 / 8 (RW 8) |
| RMSE 10 bp: 15 $`-`$ 30      | 0 / 8 (RW 8) |       0 / 8 (RW 8) | 0 / 8 (RW 8) |

**Delta inputs and carry.** Updating spot and maturity to the decision instant, the additive-basis delta, the trading-time clock and the exploratory same-day volatility fallback each change hedged SDs by at most 2.2% (Table 10). Removing financing mainly shifts means. Adding the option-implied carry to the hedge has the largest effect, up to 17.3% of hedged SD in the holdout against 3.4% in development, concentrated in multi-day calls. The no-dividend baseline remains the frozen design, and the larger holdout sensitivity is not explained by the saved aggregates.

**Table 10.** Scenario sensitivities over the eight ATM cells: maximum absolute relative change of the 60-, 30- and 15-minute gross SDs, and maximum absolute change of the 15-minute mean P&L, relative to the baseline.

| Scenario | Holdout: max. abs. relative change, hedged SD | Development (Rahul) | Holdout: max. abs. change, 15-min mean (points) | Development (Rahul) |
|:---|---:|---:|---:|---:|
| delta updated | 0.8% | 1.8% | 0.77 | 0.48 |
| delta additive | 0.2% | 0.1% | 0.05 | 0.02 |
| delta updated trading clock | 0.8% | 1.8% | 0.78 | 0.48 |
| zero financing | 3.2% | 2.3% | 9.14 | 9.65 |
| implied carry | 17.3% | 3.4% | 1.66 | 4.09 |
| iv fallback | 2.2% | 2.2% | 1.36 | 0.88 |

**Exit rules and subsamples.** Restricting to paths that can reach their full horizon changes hedged SDs by at most 2.0%, and an exit rule that liquidates once the strike is more than 1.5% from the spot raises completion to 84.9% (development 94.9%). In these subsamples and in paths without missed rebalances, only the non-significant 15-against-30-minute differences change sign.

**Moneyness.** The secondary OTM and ITM families point the same way: hourly beats static in 4 (OTM) and 5 (ITM) of eight cells after Holm adjustment, and the 15-minute cost penalty is significant in seven or eight of eight cells at 5–10 bp (Appendix A).

**Survivorship.** Completion depends strongly on the realised move (Figure 10, Table 11). In the largest-move tercile, completion at five days was 41% in the holdout against 57% in development. Broken paths have no identified P&L, and nothing guarantees that their losses would have affected all strategies equally; matching makes comparisons consistent within the surviving sample without removing the selection. Because survivors over-represent small moves, completed-path SD levels probably understate hedging risk, while the direction of any bias in the differences between frequencies is not identified.

![Figure 10](figures/publication/fig_survivorship.png)

*Figure 10. Completion rate by tercile of the absolute log spot move to the planned exit (calls and puts combined per horizon), Rahul development and holdout ATM cells.*

**Table 11.** Holdout survivorship by ATM cell: completion by move tercile (small / middle / large), median absolute log move of completed and broken paths, and the 15-minute SD after retrospective tercile reweighting (a diagnostic that uses the realised move).

| Cell | Completed / initiated | Completion by move tercile (holdout) | Same (development) | Median abs. log move, completed / broken | SD 15 min, reweighted |
|:---|---:|---:|---:|---:|---:|
| H1 CE | 201/222 | 100% / 100% / 72% | 100% / 99% / 92% | 0.32% / 1.03% | 19.25 → 19.50 |
| H1 PE | 202/221 | 100% / 100% / 74% | 99% / 99% / 93% | 0.34% / 1.03% | 18.42 → 18.94 |
| H2 CE | 175/219 | 99% / 88% / 53% | 99% / 98% / 74% | 0.48% / 1.42% | 26.46 → 27.22 |
| H2 PE | 177/218 | 100% / 90% / 53% | 99% / 98% / 76% | 0.48% / 1.42% | 26.38 → 27.32 |
| H3 CE | 166/216 | 100% / 86% / 44% | 100% / 96% / 72% | 0.43% / 2.17% | 27.91 → 28.80 |
| H3 PE | 164/215 | 100% / 84% / 44% | 99% / 96% / 74% | 0.41% / 2.14% | 32.60 → 34.29 |
| H5 CE | 162/211 | 100% / 89% / 41% | 100% / 95% / 57% | 0.67% / 2.65% | 30.03 → 30.11 |
| H5 PE | 161/210 | 100% / 88% / 41% | 99% / 95% / 57% | 0.67% / 2.65% | 39.25 → 39.93 |

## 13 Limitations

The most consequential limitation is the hedge instrument. A fractional position in the price index at the observed minute spot stands in for NIFTY futures, which neither archive contains, so basis risk, roll, margin and lot granularity are absent. Option fills are last trades in a minute rather than executable quotes, and costs are hypothetical rates, not measured spreads or market impact.

The second is survivorship. Every estimate is conditional on paths that could be completed. Completion was lower in the holdout (76.9% against 85.6% in Rahul development) and fell steeply with the size of the move, so completed and initiated paths are different populations.

The holdout is short: 78 trading days with overlapping paths carry limited effective information, roughly that of eight non-overlapping ten-day windows. This limits the precision of the estimated differences, and the inconclusive families do not establish equivalence. It was also inspected for data quality and contributed two days to a threshold calibration before evaluation, although no economic statistic had been computed on it.

The inputs carry their own uncertainty: calendar-time implied volatilities up to 15 minutes old, carry inferred from parity forwards on asynchronous closes, a derived spot for Rahul, and Rahul’s ATM $`\pm`$ 10 strike window. The residual-risk decomposition was computed on development data only.

Finally, the scope is narrow: one index, two vendors, two non-overlapping periods and a holdout of under four months, with associations measured for fixed schedules only.

## 14 Conclusion

For long NIFTY index options, most of the reduction in hedging risk available from delta rebalancing came from moving from a static hedge to hourly adjustment. On the holdout this step reduced the gross standard deviation of discounted P&L by 5.05–26.39 index points, or 19.7–45.0%, in all eight primary cells, and hedging effectiveness at hourly or finer frequency was 0.902–0.943. Beyond hourly, the changes were much smaller. Thirty-minute rebalancing had a lower gross SD than hourly rebalancing in eight of eight cells and 15-minute rebalancing a lower gross SD than 30-minute rebalancing in seven, by at most 1.28 and 1.01 points respectively, and no difference was significant after Holm adjustment.

Costs reverse the ordering of the two finest schedules. At hypothetical one-way costs of 5 and 10 basis points on traded index notional, the net RMSE of 15-minute rebalancing exceeded that of 30-minute rebalancing in every cell, by +0.75 to +5.97 and +3.17 to +13.59 points. The extra turnover adds a cost drag that shifts the P&L distribution downwards, and RMSE, measured about zero, records that shift while SD does not. A higher net RMSE therefore describes a larger expected squared hedging error, not a trading loss, and this study makes no profitability claim. The RMSE break-even cost between 15- and 30-minute rebalancing has point estimates of 0.31–3.41 bp, but none of the eight bootstrap intervals is well identified: four extend to zero, and in the other four the upper end exceeds three times the lower. No upper interval end exceeds 4.88 bp, but within that range the break-even is not located.

These estimates come from paths that survived. Only 76.9% of initiated holdout paths reached their exit, and survival was least likely after large index moves, when hedging matters most. The P&L of the broken paths is unknown, so neither the true level of hedging risk nor the direction of any bias in the comparisons can be recovered. The short holdout also limits the precision of the comparisons between 60-, 30- and 15-minute hedging, and their inconclusive classification does not establish that the schedules are equivalent.

Three extensions would address the main constraints. Hedging with NIFTY futures at observed prices would replace the theoretical spot-index position and introduce the basis and roll risk that a practitioner actually bears. Bid–ask quotes for options and futures would replace hypothetical cost rates with measured execution costs. An archive with full strike chains over a longer period would reduce survivorship and allow the residual-risk decomposition, so far computed only on development data, to be repeated out of sample.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakshi1997" class="csl-entry">

Bakshi, Gurdip, Charles Cao, and Zhiwu Chen. 1997. “Empirical Performance of Alternative Option Pricing Models.” *The Journal of Finance* 52 (5): 2003–49. <https://doi.org/10.1111/j.1540-6261.1997.tb02749.x>.

</div>

<div id="ref-bertsimas2000" class="csl-entry">

Bertsimas, Dimitris, Leonid Kogan, and Andrew W. Lo. 2000. “When Is Time Continuous?” *Journal of Financial Economics* 55 (2): 173–204. <https://doi.org/10.1016/S0304-405X(99)00049-5>.

</div>

<div id="ref-black1976" class="csl-entry">

Black, Fischer. 1976. “The Pricing of Commodity Contracts.” *Journal of Financial Economics* 3 (1–2): 167–79. <https://doi.org/10.1016/0304-405X(76)90024-6>.

</div>

<div id="ref-black1973" class="csl-entry">

Black, Fischer, and Myron Scholes. 1973. “The Pricing of Options and Corporate Liabilities.” *Journal of Political Economy* 81 (3): 637–54. <https://doi.org/10.1086/260062>.

</div>

<div id="ref-boyle1977" class="csl-entry">

Boyle, Phelim P. 1977. “Options: A Monte Carlo Approach.” *Journal of Financial Economics* 4 (3): 323–38. <https://doi.org/10.1016/0304-405X(77)90005-8>.

</div>

<div id="ref-boyle1980" class="csl-entry">

Boyle, Phelim P., and David Emanuel. 1980. “Discretely Adjusted Option Hedges.” *Journal of Financial Economics* 8 (3): 259–82. <https://doi.org/10.1016/0304-405X(80)90003-3>.

</div>

<div id="ref-brent1973" class="csl-entry">

Brent, Richard P. 1973. *Algorithms for Minimization without Derivatives*. Prentice-Hall.

</div>

<div id="ref-cox1979" class="csl-entry">

Cox, John C., Stephen A. Ross, and Mark Rubinstein. 1979. “Option Pricing: A Simplified Approach.” *Journal of Financial Economics* 7 (3): 229–63. <https://doi.org/10.1016/0304-405X(79)90015-1>.

</div>

<div id="ref-dumas1998" class="csl-entry">

Dumas, Bernard, Jeff Fleming, and Robert E. Whaley. 1998. “Implied Volatility Functions: Empirical Tests.” *The Journal of Finance* 53 (6): 2059–106. <https://doi.org/10.1111/0022-1082.00083>.

</div>

<div id="ref-ederington1979" class="csl-entry">

Ederington, Louis H. 1979. “The Hedging Performance of the New Futures Markets.” *The Journal of Finance* 34 (1): 157–70. <https://doi.org/10.1111/j.1540-6261.1979.tb02077.x>.

</div>

<div id="ref-efron1979" class="csl-entry">

Efron, Bradley. 1979. “Bootstrap Methods: Another Look at the Jackknife.” *The Annals of Statistics* 7 (1): 1–26. <https://doi.org/10.1214/aos/1176344552>.

</div>

<div id="ref-figlewski1989" class="csl-entry">

Figlewski, Stephen. 1989. “Options Arbitrage in Imperfect Markets.” *The Journal of Finance* 44 (5): 1289–311. <https://doi.org/10.1111/j.1540-6261.1989.tb02654.x>.

</div>

<div id="ref-gatheral2006" class="csl-entry">

Gatheral, Jim. 2006. *The Volatility Surface: A Practitioner’s Guide*. Wiley. <https://doi.org/10.1002/9781119202073>.

</div>

<div id="ref-glasserman2003" class="csl-entry">

Glasserman, Paul. 2003. *Monte Carlo Methods in Financial Engineering*. Stochastic Modelling and Applied Probability. Springer. <https://doi.org/10.1007/978-0-387-21617-1>.

</div>

<div id="ref-hall1991" class="csl-entry">

Hall, Peter, and Susan R. Wilson. 1991. “Two Guidelines for Bootstrap Hypothesis Testing.” *Biometrics* 47 (2). <https://doi.org/10.2307/2532163>.

</div>

<div id="ref-hodges1989" class="csl-entry">

Hodges, Stewart D., and Anthony Neuberger. 1989. “Optimal Replication of Contingent Claims under Transactions Costs.” *Review of Futures Markets* 8: 222–39.

</div>

<div id="ref-holm1979" class="csl-entry">

Holm, Sture. 1979. “A Simple Sequentially Rejective Multiple Test Procedure.” *Scandinavian Journal of Statistics* 6 (2): 65–70.

</div>

<div id="ref-hull2017" class="csl-entry">

Hull, John, and Alan White. 2017. “Optimal Delta Hedging for Options.” *Journal of Banking & Finance* 82: 180–90. <https://doi.org/10.1016/j.jbankfin.2017.05.006>.

</div>

<div id="ref-kunsch1989" class="csl-entry">

Künsch, Hans R. 1989. “The Jackknife and the Bootstrap for General Stationary Observations.” *The Annals of Statistics* 17 (3): 1217–41. <https://doi.org/10.1214/aos/1176347265>.

</div>

<div id="ref-lahiri2003" class="csl-entry">

Lahiri, S. N. 2003. *Resampling Methods for Dependent Data*. Springer Series in Statistics. Springer. <https://doi.org/10.1007/978-1-4757-3803-2>.

</div>

<div id="ref-leisen1996" class="csl-entry">

Leisen, Dietmar P. J., and Matthias Reimer. 1996. “Binomial Models for Option Valuation – Examining and Improving Convergence.” *Applied Mathematical Finance* 3 (4): 319–46. <https://doi.org/10.1080/13504869600000015>.

</div>

<div id="ref-leland1985" class="csl-entry">

Leland, Hayne E. 1985. “Option Pricing and Replication with Transactions Costs.” *The Journal of Finance* 40 (5): 1283–301. <https://doi.org/10.1111/j.1540-6261.1985.tb02383.x>.

</div>

<div id="ref-manaster1982" class="csl-entry">

Manaster, Steven, and Gary Koehler. 1982. “The Calculation of Implied Variances from the Black-Scholes Model: A Note.” *The Journal of Finance* 37 (1): 227–30. <https://doi.org/10.1111/j.1540-6261.1982.tb01105.x>.

</div>

<div id="ref-merton1973" class="csl-entry">

Merton, Robert C. 1973. “Theory of Rational Option Pricing.” *The Bell Journal of Economics and Management Science* 4 (1). <https://doi.org/10.2307/3003143>.

</div>

<div id="ref-romano2005" class="csl-entry">

Romano, Joseph P., and Michael Wolf. 2005. “Stepwise Multiple Testing as Formalized Data Snooping.” *Econometrica* 73 (4): 1237–82. <https://doi.org/10.1111/j.1468-0262.2005.00615.x>.

</div>

<div id="ref-rubinstein1994" class="csl-entry">

Rubinstein, Mark. 1994. “Implied Binomial Trees.” *The Journal of Finance* 49 (3): 771–818. <https://doi.org/10.1111/j.1540-6261.1994.tb00079.x>.

</div>

<div id="ref-quantlib" class="csl-entry">

The QuantLib contributors. n.d. *<span class="nocase">QuantLib test suite, file test-suite/europeanoption.cpp (pinned commit 0bfbd2d3)</span>*. <https://github.com/lballabio/QuantLib/blob/0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630/test-suite/europeanoption.cpp>.

</div>

<div id="ref-toft1996" class="csl-entry">

Toft, Klaus Bjerre. 1996. “On the Mean-Variance Tradeoff in Option Replication with Transactions Costs.” *Journal of Financial and Quantitative Analysis* 31 (2): 233–63. <https://doi.org/10.2307/2331181>.

</div>

<div id="ref-white2000" class="csl-entry">

White, Halbert. 2000. “A Reality Check for Data Snooping.” *Econometrica* 68 (5): 1097–126. <https://doi.org/10.1111/1468-0262.00152>.

</div>

<div id="ref-wilson1927" class="csl-entry">

Wilson, Edwin B. 1927. “Probable Inference, the Law of Succession, and Statistical Inference.” *Journal of the American Statistical Association* 22 (158): 209–12. <https://doi.org/10.1080/01621459.1927.10502953>.

</div>

</div>

## Appendix A. Detailed holdout tables and supporting materials

The tables below report every primary-family cell. “Dev.” is the matching Rahul development estimate, intervals are unadjusted 95% paired moving-block bootstrap intervals (block 10, $`B = 10{,}000`$), and $`p_{\mathrm{Holm}}`$ is adjusted within the family of eight. Differences are in index points per option unit.

**Table 12.** Gross SD, 60 minutes minus static (left) and 30 minus 60 minutes (right), per cell.

| Cell | $`n`$ | Dev. | Holdout | 95% CI | $`p_{\mathrm{Holm}}`$ | Dev. | Holdout | 95% CI | $`p_{\mathrm{Holm}}`$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 CE | 201 | −6.39 | −5.05 | \[−8.09, −2.12\] | 0.0013 | −0.76 | −0.31 | \[−1.53, 0.69\] | 1.0000 |
| H1 PE | 202 | −5.90 | −5.41 | \[−8.00, −2.14\] | 0.0010 | −0.46 | −0.99 | \[−2.00, −0.22\] | 0.2168 |
| H2 CE | 175 | −12.66 | −8.95 | \[−12.78, −4.38\] | 0.0008 | −0.15 | −0.67 | \[−2.43, 0.98\] | 1.0000 |
| H2 PE | 177 | −11.93 | −8.19 | \[−12.34, −3.93\] | 0.0008 | −0.14 | −1.08 | \[−2.57, −0.38\] | 0.5357 |
| H3 CE | 166 | −17.68 | −16.42 | \[−20.86, −8.17\] | 0.0008 | −0.07 | −0.85 | \[−2.60, 0.73\] | 1.0000 |
| H3 PE | 164 | −15.92 | −15.90 | \[−20.45, −9.38\] | 0.0008 | −0.07 | −1.22 | \[−2.39, −0.27\] | 0.2168 |
| H5 CE | 162 | −20.99 | −26.39 | \[−31.72, −16.29\] | 0.0008 | −0.67 | −1.28 | \[−4.34, 1.27\] | 1.0000 |
| H5 PE | 161 | −18.69 | −25.60 | \[−30.50, −17.18\] | 0.0008 | −0.57 | −1.07 | \[−3.13, 0.88\] | 1.0000 |

**Table 13.** Gross SD, 15 minus 30 minutes, per cell.

| Cell  | $`n`$ |  Dev. | Holdout |           95% CI | $`p_{\mathrm{Holm}}`$ |
|:------|------:|------:|--------:|-----------------:|----------------------:|
| H1 CE |   201 | −0.12 |   −0.96 | \[−1.97, −0.25\] |                0.3122 |
| H1 PE |   202 | −0.19 |   −0.17 |  \[−1.18, 0.80\] |                1.0000 |
| H2 CE |   175 | +0.07 |   −0.91 | \[−1.75, −0.18\] |                0.1984 |
| H2 PE |   177 | +0.31 |   −0.19 |  \[−0.95, 0.85\] |                1.0000 |
| H3 CE |   166 | +1.21 |   −0.82 |  \[−2.30, 0.29\] |                1.0000 |
| H3 PE |   164 | +1.46 |   +0.05 |  \[−1.42, 1.13\] |                1.0000 |
| H5 CE |   162 | +3.92 |   −1.01 |  \[−2.29, 0.24\] |                0.7811 |
| H5 PE |   161 | +4.57 |   −0.25 |  \[−1.84, 1.31\] |                1.0000 |

**Table 14.** Net RMSE, 15 minus 30 minutes, at 5 bp (left) and 10 bp (right), per cell.

| Cell | $`n`$ | Dev. | Holdout | 95% CI | $`p_{\mathrm{Holm}}`$ | Dev. | Holdout | 95% CI | $`p_{\mathrm{Holm}}`$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 CE | 201 | +1.14 | +0.75 | \[0.06, 1.10\] | 0.0167 | +3.24 | +3.17 | \[2.71, 3.50\] | 0.0008 |
| H1 PE | 202 | +1.07 | +1.88 | \[1.40, 2.44\] | 0.0008 | +3.20 | +4.24 | \[3.65, 5.07\] | 0.0008 |
| H2 CE | 175 | +2.30 | +1.97 | \[1.32, 2.65\] | 0.0008 | +5.80 | +5.97 | \[5.16, 6.87\] | 0.0008 |
| H2 PE | 177 | +2.30 | +2.78 | \[2.04, 3.80\] | 0.0008 | +5.78 | +6.69 | \[5.85, 8.01\] | 0.0008 |
| H3 CE | 166 | +3.58 | +3.44 | \[2.49, 4.02\] | 0.0008 | +7.99 | +8.69 | \[7.55, 9.48\] | 0.0008 |
| H3 PE | 164 | +3.61 | +4.24 | \[3.24, 4.96\] | 0.0008 | +7.99 | +9.62 | \[8.61, 10.75\] | 0.0008 |
| H5 CE | 162 | +6.07 | +5.25 | \[4.06, 6.20\] | 0.0008 | +11.90 | +12.52 | \[10.97, 13.74\] | 0.0008 |
| H5 PE | 161 | +6.41 | +5.97 | \[4.82, 7.00\] | 0.0008 | +12.14 | +13.59 | \[12.14, 15.19\] | 0.0008 |

**Table 15.** Holdout gross SD by strategy (index points), hedging effectiveness at 60 and 15 minutes with the per-cell bootstrap interval (block $`\max(5, 2H)`$, 2,000 replicates), and the development HE at 15 minutes.

| Cell | $`n`$ | Unh. | Static | Daily | 60 | 30 | 15 | HE 60 | HE 15 \[95% CI\] | Dev. HE 15 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 CE | 201 | 65.7 | 25.6 | 25.6 | 20.5 | 20.2 | 19.3 | 0.902 | 0.914 \[0.868, 0.937\] | 0.916 |
| H1 PE | 202 | 66.8 | 25.0 | 25.0 | 19.6 | 18.6 | 18.4 | 0.914 | 0.924 \[0.882, 0.949\] | 0.903 |
| H2 CE | 175 | 100.1 | 37.0 | 34.2 | 28.0 | 27.4 | 26.5 | 0.921 | 0.930 \[0.891, 0.949\] | 0.929 |
| H2 PE | 177 | 90.1 | 35.8 | 32.4 | 27.7 | 26.6 | 26.4 | 0.906 | 0.914 \[0.847, 0.950\] | 0.923 |
| H3 CE | 166 | 96.9 | 46.0 | 42.3 | 29.6 | 28.7 | 27.9 | 0.907 | 0.917 \[0.875, 0.940\] | 0.919 |
| H3 PE | 164 | 109.7 | 49.7 | 45.4 | 33.8 | 32.6 | 32.6 | 0.905 | 0.912 \[0.860, 0.939\] | 0.912 |
| H5 CE | 162 | 125.7 | 58.7 | 54.0 | 32.3 | 31.0 | 30.0 | 0.934 | 0.943 \[0.923, 0.953\] | 0.900 |
| H5 PE | 161 | 132.8 | 66.2 | 59.1 | 40.6 | 39.5 | 39.3 | 0.907 | 0.913 \[0.874, 0.940\] | 0.875 |

**Table 16.** Holdout net RMSE (index points) by one-way hedge cost; each entry gives static / 60 / 30 / 15 minutes. The 0.5 and 1 bp scenarios are in the holdout report.

| Cell | 0 bp | 2 bp | 5 bp | 10 bp |
|:---|---:|---:|---:|---:|
| H1 CE | 25.5/20.5/20.2/19.2 | 25.9/21.2/21.0/20.5 | 28.1/25.0/25.5/26.3 | 35.2/35.7/37.7/40.9 |
| H1 PE | 26.9/22.0/21.1/21.0 | 29.0/24.9/24.5/25.1 | 33.0/30.7/31.2/33.1 | 41.6/42.3/44.3/48.6 |
| H2 CE | 38.9/28.7/28.0/27.0 | 40.8/31.1/30.8/30.7 | 44.5/37.2/38.1/40.0 | 52.4/51.2/54.2/60.1 |
| H2 PE | 43.1/32.8/31.9/31.6 | 45.8/36.9/36.6/37.3 | 50.4/44.2/45.3/48.1 | 59.2/58.6/62.0/68.7 |
| H3 CE | 54.8/33.2/32.3/31.3 | 57.6/37.9/37.7/38.2 | 62.4/46.9/48.4/51.8 | 71.3/64.7/69.3/77.9 |
| H3 PE | 64.0/42.3/41.1/40.9 | 67.0/47.4/47.2/48.6 | 71.9/56.4/58.0/62.3 | 80.7/73.4/78.2/87.8 |
| H5 CE | 79.6/41.9/40.1/38.9 | 83.0/49.3/49.0/50.0 | 88.4/62.0/64.1/69.3 | 98.0/85.0/91.4/104.0 |
| H5 PE | 93.7/56.1/54.5/53.8 | 97.0/63.2/63.0/64.7 | 102.3/75.1/77.3/83.3 | 111.4/96.9/103.3/116.9 |

**Table 17.** Secondary OTM and ITM families (separate date draws; not part of the replication score).

| Moneyness | Family | Finer lower (point) | Holm, finer lower | Holm, finer higher |
|:---|:---|---:|---:|---:|
| OTM | SD: 60 $`-`$ static | 8/8 | 4/8 | 0/8 |
| OTM | SD: 30 $`-`$ 60 | 8/8 | 3/8 | 0/8 |
| OTM | SD: 15 $`-`$ 30 | 8/8 | 1/8 | 0/8 |
| OTM | RMSE 5 bp: 15 $`-`$ 30 | 0/8 | 0/8 | 7/8 |
| OTM | RMSE 10 bp: 15 $`-`$ 30 | 0/8 | 0/8 | 8/8 |
| ITM | SD: 60 $`-`$ static | 8/8 | 5/8 | 0/8 |
| ITM | SD: 30 $`-`$ 60 | 7/8 | 0/8 | 0/8 |
| ITM | SD: 15 $`-`$ 30 | 7/8 | 1/8 | 0/8 |
| ITM | RMSE 5 bp: 15 $`-`$ 30 | 1/8 | 0/8 | 7/8 |
| ITM | RMSE 10 bp: 15 $`-`$ 30 | 0/8 | 0/8 | 8/8 |

**Table 18.** Supporting reports in the repository.

| Material | Content |
|:---|:---|
| [Holdout evaluation report](hedging_holdout.md) | single holdout run, full statistical appendix, output checks |
| [Development hedging report](hedging_development.md) | development results, methodological review, diagnostics |
| [Frozen protocol](phase5_protocol.md) | design, metrics and holdout specification |
| [Implied volatility analysis](implied_volatility_analysis.md) and [review](implied_volatility_review.md) | historical implied volatility, robustness, corrections |
| [Pricing validation report](pricing_model_validation.md) | numerical validation of the pricing models |
| [Dataset profile](phase2b_dataset_profile.md), [expiry calendar audit](expiry_calendar_audit.md), [data audit](data_foundation_audit.md) | data construction and audits |
| [Methodology notes](../docs/methodology.md), [reproducibility guide](../docs/reproducibility.md) | implementation conventions; rebuild instructions |

## Appendix B. Derivations

**Spot delta from the forward delta.** With $`V = D\,w[F N(w d_1) - K N(w d_2)]`$, the identity $`F\,n(d_1) = K\,n(d_2)`$ gives $`\partial V/\partial F = D\,w N(w d_1) = D\,\Delta^{\mathrm{fwd}}`$, with $`\Delta^{\mathrm{fwd}} = N(d_1)`$ for calls and $`N(d_1) - 1`$ for puts. If the carry rate $`b = \ln(F/S)/T`$ is held fixed, $`F = S e^{bT}`$ and $`\partial F/\partial S = F/S`$, so $`\partial V/\partial S = D\,(F/S)\,\Delta^{\mathrm{fwd}}`$. Writing $`b = r - q`$ gives $`D\,F/S = e^{-qT}`$, the Black–Scholes delta $`w e^{-qT}N(wd_1)`$. If instead the basis $`F - S`$ is held fixed, $`\partial F/\partial S = 1`$ and the delta is $`D\,\Delta^{\mathrm{fwd}}`$.

**Self-financing identity.** Let $`B_t = \exp(\int_0^t r_u\,du)`$ be the cash-account numéraire and $`D_i = 1/B_{t_i}`$. A hedge trade exchanges cash and index at the same price, so discounted wealth changes only through price moves, carry and costs:

``` math
\tilde\Pi = D_n P_n - P_0 + \sum_{i=0}^{n-1} h_i\,(D_{i+1} S_{i+1} - D_i S_i) + \sum_{i=1}^{n} D_i\,\kappa_i - \sum_{i=0}^{n} D_i\, c_i . \tag{8}
```
This expression does not use the ledger recursion (4) and served as the independent check in the accounting audit. Each cost is discounted from the date it is paid, so a cost incurred early forgoes interest until the exit.

**Linearity in costs and break-even.** From (8), $`\tilde\Pi(k) = \tilde\Pi(0) - k\,a`$ with $`a = \sum_i D_i |\delta h_i| S_i`$. For strategies $`A`$ and $`B`$ on the same paths, with gross discounted P&L $`g`$, the difference in mean squared P&L is

``` math
f(k) = \overline{(g_A - k a_A)^2} - \overline{(g_B - k a_B)^2} = \big(\overline{a_A^2} - \overline{a_B^2}\big)k^2 - 2\big(\overline{g_A a_A} - \overline{g_B a_B}\big)k + \big(\overline{g_A^2} - \overline{g_B^2}\big), \tag{9}
```
where bars denote means over paths. The RMSE break-even is the smallest non-negative root of $`f`$ at which its sign changes; the variance and mean criteria are treated in the same way, with centred moments and linearly respectively. Linear, degenerate and no-root cases are classified rather than forced.

**Discretisation variance.** Consider a long option hedged with the signed index position $`h_t`$. Fill $`k`$ at time $`e_k`$ sets the hedge decided at the earlier instant $`d_k \le e_k`$, and the position is held until the next fill, so $`h_t = -\Delta(d_k, S_{d_k})`$ for $`t \in (e_k, e_{k+1}]`$. The residual delta of the combined position is

``` math
\Delta_t + h_t = \Delta(t, S_t) - \Delta(d_k, S_{d_k}) \approx \Gamma_t\,(S_t - S_{d_k}), \tag{10}
```
a first-order expansion in the spot that neglects the change of delta with time between $`d_k`$ and $`t`$. Assume a Black–Scholes market with constant volatility $`\sigma`$ known to the hedger, options valued at model prices (so that implied volatility does not change), no costs, and interest effects within an interval ignored. The hedging error accumulates as $`\int (\Delta_t + h_t)\,dS_t`$, a martingale, so by the Itô isometry its variance is $`\int \mathbb{E}[(\Delta_t + h_t)^2 \sigma^2 S_t^2]\,dt`$. Using (10) and $`\mathbb{E}[(S_t - S_{d_k})^2 \mid S_{d_k}] \approx \sigma^2 S^2 (t - d_k)`$ over short intervals, with $`\Gamma`$ and $`S`$ approximately constant within an interval,

``` math
\operatorname{Var} \approx \sigma^4 \int \mathbb{E}[\Gamma_t^2 S_t^4]\,(t - d_k)\,dt . \tag{11}
```
With fills every $`\Delta`$ and a constant delay $`\delta = e_k - d_k`$, each interval contributes $`\int_{e_k}^{e_k+\Delta} (t - d_k)\,dt = \Delta(\delta + \Delta/2)`$, so the variance over a horizon $`T`$ is proportional to $`T(\Delta/2 + \delta)`$. In the synthetic market every fill occurs one minute after its decision, giving an intraday SD ratio of $`\sqrt{(7.5 + 1)/(30 + 1)} = 0.524`$ between 15- and 60-minute rebalancing, slightly above the zero-delay value of 0.5. In historical data the delay ranges from one to five minutes. Overnight steps add a term that intraday rebalancing cannot remove.

## Appendix C. Reproducibility and provenance

The holdout was evaluated once, on 2026-12-17, by a command that refuses to run unless an authorisation manifest matches every material code, protocol and reference file, and that refuses to run again once its outputs exist (Table 19).

**Table 19.** Provenance of the frozen evaluation and its inputs (digests abbreviated; full values in the manifests).

| Item | Value |
|:---|:---|
| Protocol | `reports/phase5_protocol.md`, SHA-256 `8618f188…70a0dd0d` |
| Frozen code | commit `d67dd5e469f9` |
| Authorisation commit | commit `1b23872c031f` |
| Reviewer declaration | ChatGPT (AI code and statistical review), 2026-12-17 |
| Final authorisation manifest | `reports/hedging_development_final.json`, SHA-256 `716e73d8…02a9ba30` |
| Holdout result | `reports/hedging_holdout.json`, SHA-256 `d5a364b6…8b76f308` |
| Development result | `reports/hedging_development.json`, SHA-256 `43033925…acd31c35` |
| Raw archive (Rahul) | SHA-256 `05d6adb6…ca138626` |
| Raw archive (Senthil) | SHA-256 `14b8bbe6…28b1ecef` |

This report is generated from committed aggregate outputs only, with `PYTHONPATH=src python -m publication.build`. The build verifies the digests of the protocol, the development and holdout results and both manifests before reading any input, and it never loads market data. Numerical tables and most quantitative statements are filled from the saved results. The remaining literal numbers are model or protocol constants, calendar facts, or data-construction counts, and are checked against the stage reports by the publication tests. Rebuild instructions are in [the reproducibility guide](../docs/reproducibility.md).
