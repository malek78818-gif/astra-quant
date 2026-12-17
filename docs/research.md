# Statistical research engine (M5)

Every study in `astra.research` returns a `ResearchResult` with:

- `question`, `assumptions`, `inputs` (including the sample start and end) and `n_obs`;
- `estimates`: value, standard error, confidence (or credible) interval and p-value where defined;
- `diagnostics`: residual tests, critical values, convergence flags;
- `history`: the statistic through time where one exists (spreads, slopes, conditional volatility, regime
  probabilities);
- `limitations` and `warnings`;
- `data_source`: required. A snapshot id or vendor batch for real data, or a `synthetic:` label, which adds a
  warning that the result is not evidence about any market.

Studies refuse to run on too few observations (`InsufficientDataError`) instead of returning a fragile number.

| Module | Function | Method | Reference check in tests |
| --- | --- | --- | --- |
| Regression | `ols` | OLS with Newey-West HAC errors | Closed-form OLS and a hand-built NW sandwich |
| Regression | `logit` | Logistic regression, HC1 errors, Brier score | Recovers planted coefficients |
| Momentum | `time_series_momentum` | Forward return on trailing return, non-overlapping samples, sign hit rate | Detects planted persistent drift; final-price shock changes no signal |
| Momentum | `cross_sectional_momentum` | Top-minus-bottom quantile spread, NW errors | Planted per-name drift; delisted names kept |
| Mean reversion | `mean_reversion_study`, `half_life`, `variance_ratio` | ADF, KPSS, AR(1) half-life, Lo-MacKinlay robust VR | VR, z and p match `arch.unitroot.VarianceRatio`; known AR(1) half-life inside the interval |
| Cointegration | `engle_granger`, `johansen` | Two-step EG with MacKinnon values; Johansen trace | Planted relationship found; independent walks not |
| Pairs | `pairs_study` | Hedge ratio, mean and volatility frozen on a formation window, tested after it | Changing test-window prices leaves formation estimates unchanged |
| Factors | `time_series_factor_model`, `fama_macbeth` | Factor regression with annualised alpha; FM with NW errors | Recovers planted betas and premium; noise characteristic not significant |
| Bayesian | `bayesian_mean_return`, `bayesian_hit_rate` | Normal-Inverse-Gamma and Beta-Binomial conjugate posteriors | Posterior mean and P(mean > 0) match a brute-force grid posterior |
| Volatility | `garch_study` | GARCH(1,1), QML errors, parameters frozen at `fit_end` | Recovers planted parameters; own filter equals `arch` in sample; later returns do not move earlier volatility |
| Regimes | `markov_regimes` | 2-state switching mean and variance, filtered with frozen parameters | Recovers planted volatilities; filtered state accuracy > 90%; later data do not move earlier probabilities |
| Multiple testing | `benjamini_hochberg`, `holm` | FDR and FWER control | Match `statsmodels.stats.multitest` |

## Point-in-time rules

- Signals are built from data at or before the formation date; targets start after it.
- Models with estimated parameters (`garch_study`, `markov_regimes`, `pairs_study`) take a cut-off. Output after
  the cut-off uses frozen parameters and is marked `in_sample = False`.
- Smoothed regime probabilities use the full sample and are named `..._not_pit`; they are for description only.
- `arch`'s `fix()` starts its variance recursion from a value built with the full-sample mean. That leaks later
  data into early volatilities, so `garch_filter` runs the recursion itself from the fit-window start value.
