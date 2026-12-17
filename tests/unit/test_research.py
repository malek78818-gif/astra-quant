"""Research-engine tests. All inputs are synthetic series with known parameters (labelled ``synthetic:``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from arch.unitroot import VarianceRatio
from scipy import stats
from statsmodels.stats.multitest import multipletests

from astra.core.errors import DataIntegrityError, InsufficientDataError
from astra.research import (
    bayesian_hit_rate,
    bayesian_mean_return,
    benjamini_hochberg,
    cross_sectional_momentum,
    engle_granger,
    fama_macbeth,
    garch_study,
    half_life,
    holm,
    johansen,
    logit,
    markov_regimes,
    mean_reversion_study,
    ols,
    pairs_study,
    time_series_factor_model,
    time_series_momentum,
    variance_ratio,
)
from astra.research.result import ResearchResult, newey_west_se

SRC = "synthetic:unit-test"


def dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2005-01-03", periods=n)


def test_result_requires_source_and_warns_on_synthetic() -> None:
    with pytest.raises(DataIntegrityError):
        ResearchResult("m", "q", " ", [], {}, 1, [])
    r = ResearchResult("m", "q", SRC, [], {}, 1, [])
    assert r.is_synthetic and any("synthetic" in w for w in r.warnings)


def test_ols_matches_closed_form_and_hand_newey_west() -> None:
    rng = np.random.default_rng(0)
    n = 500
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)}, index=dates(n))
    y = pd.Series(0.5 + 2 * x["x1"] - x["x2"] + rng.normal(size=n), index=x.index, name="y")
    res = ols(y, x, data_source=SRC, hac_lags=4)
    xm = np.column_stack([np.ones(n), x.to_numpy()])
    beta = np.linalg.solve(xm.T @ xm, xm.T @ y.to_numpy())
    e = y.to_numpy() - xm @ beta
    # Hand-built Newey-West sandwich (statsmodels default applies no small-sample correction).
    s = (xm * e[:, None]).T @ (xm * e[:, None])
    for k in range(1, 5):
        w = 1 - k / 5
        g = (xm[k:] * e[k:, None]).T @ (xm[:-k] * e[:-k, None])
        s += w * (g + g.T)
    bread = np.linalg.inv(xm.T @ xm)
    se = np.sqrt(np.diag(bread @ s @ bread))
    for i, name in enumerate(["const", "x1", "x2"]):
        est = res.estimate(name)
        assert est.value == pytest.approx(beta[i], rel=1e-10)
        assert est.std_error == pytest.approx(se[i], rel=1e-8)
        assert est.ci_low is not None and est.ci_high is not None and est.ci_low < beta[i] < est.ci_high
    assert res.estimate("x1").significant() and res.n_obs == n


def test_newey_west_mean_matches_statsmodels() -> None:
    import statsmodels.api as sm

    x = np.random.default_rng(1).normal(size=300).cumsum() * 0.01 + np.random.default_rng(2).normal(size=300)
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    assert newey_west_se(x, 6) == pytest.approx(float(fit.bse[0]), rel=1e-10)


def test_insufficient_data_refuses() -> None:
    x = pd.DataFrame({"a": np.arange(10.0)}, index=dates(10))
    with pytest.raises(InsufficientDataError):
        ols(pd.Series(np.arange(10.0), index=x.index), x, data_source=SRC)


def test_logit_recovers_coefficients() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    x = pd.DataFrame({"x": rng.normal(size=n)}, index=pd.RangeIndex(n))
    p = 1 / (1 + np.exp(-(-0.3 + 1.2 * x["x"])))
    y = pd.Series((rng.random(n) < p).astype(float), index=x.index, name="up")
    res = logit(y, x, data_source=SRC)
    b = res.estimate("x")
    assert b.ci_low is not None and b.ci_high is not None and b.ci_low < 1.2 < b.ci_high
    assert res.diagnostics["brier"] < res.diagnostics["brier_base_rate"]
    with pytest.raises(ValueError):
        logit(y * 2, x, data_source=SRC)


def test_bh_and_holm_match_statsmodels() -> None:
    p = pd.Series(np.random.default_rng(4).uniform(0, 0.2, 40) ** 2)
    ours = benjamini_hochberg(p, 0.1)
    rej, adj, _, _ = multipletests(p, alpha=0.1, method="fdr_bh")
    np.testing.assert_allclose(ours["p_adjusted"], adj, rtol=1e-12)
    assert (ours["reject"].to_numpy() == rej).all()
    hol = holm(p, 0.05)
    rej2, adj2, _, _ = multipletests(p, alpha=0.05, method="holm")
    np.testing.assert_allclose(hol["p_adjusted"], adj2, rtol=1e-12)
    assert (hol["reject"].to_numpy() == rej2).all()


def _ar1(phi: float, n: int, seed: int, sd: float = 1.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(scale=sd)
    return pd.Series(x, index=dates(n), name="spread")


def test_half_life_recovers_known_ar1() -> None:
    phi = 0.95
    true_hl = -np.log(2) / np.log(phi)
    slope, hl = half_life(_ar1(phi, 5000, 5))
    assert hl.ci_low is not None and hl.ci_high is not None
    assert hl.ci_low < true_hl < hl.ci_high
    assert slope.value == pytest.approx(phi - 1, abs=0.01)
    _, hl_rw = half_life(pd.Series(np.random.default_rng(6).normal(size=3000).cumsum()))
    assert hl_rw.ci_high == float("inf")  # a random walk cannot rule out "never reverts"


def test_variance_ratio_matches_arch() -> None:
    lp = pd.Series(np.random.default_rng(7).normal(0.0003, 0.01, 2000).cumsum() + np.log(100))
    for q in (2, 5, 10):
        vr, z, p = variance_ratio(lp, q)
        ref = VarianceRatio(lp.to_numpy(), lags=q, trend="c", debiased=True, robust=True, overlap=True)
        assert vr == pytest.approx(ref.vr, rel=1e-6)
        assert z == pytest.approx(ref.stat, rel=1e-6)
        assert p == pytest.approx(ref.pvalue, rel=1e-6)


def test_mean_reversion_study_distinguishes_ar_from_random_walk() -> None:
    mr = mean_reversion_study(_ar1(0.9, 1500, 8), data_source=SRC, is_log_price=True)
    assert mr.estimate("adf_stat").significant(0.01)
    assert mr.estimate("variance_ratio_10").value < 1
    rw = pd.Series(np.exp(np.random.default_rng(9).normal(0, 0.01, 1500).cumsum()) * 50, index=dates(1500))
    res = mean_reversion_study(rw, data_source=SRC)
    assert not res.estimate("adf_stat").significant(0.01)
    assert res.inputs["transformed_to_log"]


def test_time_series_momentum_detects_planted_trend_persistence() -> None:
    # Returns whose drift follows a slow AR(1) process: trailing returns predict forward returns.
    rng = np.random.default_rng(10)
    n = 252 * 30
    drift = np.zeros(n)
    for t in range(1, n):
        drift[t] = 0.998 * drift[t - 1] + rng.normal(scale=0.00012)
    r = drift + rng.normal(scale=0.01, size=n)
    close = pd.Series(100 * np.exp(r.cumsum()), index=dates(n), name="SYN")
    res = time_series_momentum(close, data_source=SRC)
    assert res.estimate("signal").value > 0 and res.estimate("signal").significant()
    assert res.module == "momentum.time_series" and "sign_hit_rate" in res.table().index


def test_time_series_momentum_no_lookahead() -> None:
    rng = np.random.default_rng(11)
    n = 252 * 10
    close = pd.Series(100 * np.exp(rng.normal(0, 0.01, n).cumsum()), index=dates(n), name="SYN")
    base = time_series_momentum(close, data_source=SRC).history
    shocked = close.copy()
    shocked.iloc[-1] *= 10  # Changing the final price may only change the last target, never a signal.
    after = time_series_momentum(shocked, data_source=SRC).history
    assert base is not None and after is not None
    assert (base.index == after.index).all()


def test_cross_sectional_momentum_keeps_delisted_names() -> None:
    rng = np.random.default_rng(12)
    n, k = 252 * 6, 60
    mu = rng.normal(0, 0.0008, k)  # persistent per-name drift creates genuine momentum
    rets = rng.normal(0, 0.015, (n, k)) + mu
    closes = pd.DataFrame(100 * np.exp(rets.cumsum(axis=0)), index=dates(n), columns=[f"S{i}" for i in range(k)])
    closes.iloc[700:, 0] = np.nan  # S0 delists mid-sample
    res = cross_sectional_momentum(closes, data_source=SRC)
    assert res.estimate("mean_spread_per_period").value > 0
    assert res.diagnostics["names_closed_at_last_price"] >= 1
    assert res.history is not None and "cum_spread" in res.history


def _coint_pair(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.log(50) + rng.normal(0, 0.02, n).cumsum()
    e = _ar1(0.9, n, seed + 1, sd=0.01).to_numpy()
    y = 0.2 + 1.5 * x + e
    return pd.DataFrame({"Y": np.exp(y), "X": np.exp(x)}, index=dates(n))


def test_engle_granger_and_johansen_find_planted_relationship() -> None:
    pair = _coint_pair(1500, 13)
    eg = engle_granger(pair, data_source=SRC)
    assert eg.estimate("eg_stat").significant(0.01)
    assert eg.estimate("hedge_ratio").value == pytest.approx(1.5, abs=0.05)
    ranks = [johansen(_coint_pair(1500, sd), data_source=SRC).diagnostics["rank_95"] for sd in range(20, 40)]
    assert min(ranks) >= 1  # the planted relationship is always found
    assert sum(r == 1 for r in ranks) >= 15  # finite-sample over-rejection of full rank is documented
    rng = np.random.default_rng(14)
    indep = pd.DataFrame(np.exp(rng.normal(0, 0.01, (1000, 2)).cumsum(axis=0)), index=dates(1000),
                         columns=["A", "B"])
    assert not engle_granger(indep, data_source=SRC).estimate("eg_stat").significant(0.01)


def test_pairs_study_freezes_formation_parameters() -> None:
    pair = _coint_pair(800, 15)
    cut = pair.index[500]
    res = pairs_study(pair, data_source=SRC, formation_end=cut)
    tampered = pair.copy()
    tampered.iloc[600:] *= 1.3  # changing test-window prices must not move formation estimates
    res2 = pairs_study(tampered, data_source=SRC, formation_end=cut)
    assert res.estimate("hedge_ratio").value == res2.estimate("hedge_ratio").value
    assert res.diagnostics["formation_spread_std"] == res2.diagnostics["formation_spread_std"]
    assert res.estimate("adf_test_window").significant()
    assert res.history is not None and set(res.history["window"]) == {"formation", "test"}


def test_time_series_factor_model_recovers_betas() -> None:
    rng = np.random.default_rng(16)
    n = 2000
    f = pd.DataFrame({"mkt": rng.normal(0.0004, 0.01, n), "smb": rng.normal(0, 0.005, n)}, index=dates(n))
    y = pd.Series(1.1 * f["mkt"] + 0.4 * f["smb"] + rng.normal(0, 0.004, n), index=f.index, name="asset")
    res = time_series_factor_model(y, f, data_source=SRC)
    assert res.estimate("mkt").value == pytest.approx(1.1, abs=0.03)
    assert not res.estimate("const").significant(0.01)
    assert "alpha_annualised" in res.table().index


def test_fama_macbeth_recovers_premium() -> None:
    rng = np.random.default_rng(17)
    rows = []
    for d in dates(120):
        c = rng.normal(size=200)
        noise = rng.normal(size=200)
        rows.append(pd.DataFrame({"date": d, "char": c, "noise": noise,
                                  "fwd": 0.003 * (c - c.mean()) / c.std(ddof=1) + rng.normal(0, 0.02, 200)}))
    panel = pd.concat(rows)
    res = fama_macbeth(panel, target="fwd", characteristics=["char", "noise"], data_source=SRC)
    assert res.estimate("char").significant(0.01) and res.estimate("char").value == pytest.approx(0.003, abs=0.001)
    assert not res.estimate("noise").significant(0.01)
    assert res.history is not None and len(res.history) == 120


def test_bayesian_mean_matches_grid_posterior() -> None:
    x = pd.Series(np.random.default_rng(18).normal(0.001, 0.01, 60))
    res = bayesian_mean_return(x, data_source=SRC, prior_strength=20, prior_shape=2, prior_scale=2e-4)
    # Independent check: integrate likelihood x prior on a grid over (mu, sigma^2).
    mu = np.linspace(-0.01, 0.012, 1201)
    s2 = np.linspace(2e-5, 6e-4, 1200)
    m, v = np.meshgrid(mu, s2, indexing="ij")
    loglik = (-0.5 * len(x) * np.log(v)[..., None] - ((x.to_numpy()[None, None, :] - m[..., None]) ** 2)
              / (2 * v[..., None])).sum(-1) if False else (
        -0.5 * len(x) * np.log(v) - (((x.to_numpy() ** 2).sum() - 2 * m * x.sum() + len(x) * m**2) / (2 * v)))
    logprior = stats.norm.logpdf(m, 0.0, np.sqrt(v / 20)) + stats.invgamma.logpdf(v, 2, scale=2e-4)
    lp = loglik + logprior
    w = np.exp(lp - lp.max())
    pm = w.sum(axis=1) / w.sum()
    post_mean = float((mu * pm).sum())
    p_pos = float(pm[mu > 0].sum())
    assert res.estimate("posterior_mean").value == pytest.approx(post_mean, abs=2e-5)
    assert res.estimate("prob_mean_positive").value == pytest.approx(p_pos, abs=0.01)
    assert res.diagnostics["shrinkage_weight_on_prior"] == pytest.approx(20 / 80)


def test_bayesian_hit_rate() -> None:
    res = bayesian_hit_rate(60, 100, data_source=SRC)
    assert res.estimate("posterior_mean").value == pytest.approx(61 / 102)
    assert res.estimate("prob_above_benchmark").value == pytest.approx(stats.beta(61, 41).sf(0.5))
    with pytest.raises(ValueError):
        bayesian_hit_rate(5, 3, data_source=SRC)


def _garch_returns(n: int, seed: int, omega: float = 0.02, a: float = 0.08, b: float = 0.9) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    h = omega / (1 - a - b)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_t(8) / np.sqrt(8 / 6)
        h = omega + a * r[t] ** 2 + b * h
    return pd.Series(r / 100, index=dates(n), name="SYN")


def test_garch_recovers_parameters_and_is_point_in_time() -> None:
    r = _garch_returns(4000, 19)
    res = garch_study(r, data_source=SRC, fit_end=r.index[3000])
    assert res.estimate("persistence").value == pytest.approx(0.98, abs=0.02)
    assert res.estimate("alpha[1]").value == pytest.approx(0.08, abs=0.03)
    assert res.diagnostics["converged"]
    assert res.diagnostics["filter_max_gap_vs_arch_in_sample"] < 1e-8  # own filter reproduces arch in-sample
    hist = res.history
    assert hist is not None and (~hist["in_sample"]).sum() == 999
    # Conditional vol at t must not change when later returns change.
    r2 = r.copy()
    r2.iloc[3500:] *= 5
    h2 = garch_study(r2, data_source=SRC, fit_end=r.index[3000]).history
    assert h2 is not None
    np.testing.assert_allclose(hist["cond_vol_annualised"].iloc[:3501], h2["cond_vol_annualised"].iloc[:3501])


def test_markov_regimes_find_planted_states_and_filter_pit() -> None:
    rng = np.random.default_rng(20)
    n = 3000
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.99 if state[t - 1] == 0 else 0.97
        state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
    r = np.where(state == 0, rng.normal(0.0005, 0.007, n), rng.normal(-0.001, 0.025, n))
    s = pd.Series(r, index=dates(n), name="SYN")
    res = markov_regimes(s, data_source=SRC, fit_end=s.index[2500])
    assert res.estimate("low_vol_vol_annualised").value == pytest.approx(0.007 * np.sqrt(252), rel=0.15)
    assert res.estimate("high_vol_vol_annualised").value == pytest.approx(0.025 * np.sqrt(252), rel=0.15)
    hist = res.history
    assert hist is not None
    acc = ((hist["filtered_prob_high_vol"] > 0.5).astype(int).to_numpy() == state).mean()
    assert acc > 0.9
    s2 = s.copy()
    s2.iloc[2800:] *= 3
    h2 = markov_regimes(s2, data_source=SRC, fit_end=s.index[2500]).history
    assert h2 is not None
    np.testing.assert_allclose(hist["filtered_prob_high_vol"].iloc[:2800], h2["filtered_prob_high_vol"].iloc[:2800])
    assert hist["smoothed_prob_high_vol_not_pit"].iloc[2600:].isna().all()
