from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.backtest import BacktestConfig, CostModel, cost_sensitivity, performance, run_backtest
from astra.backtest.data import market_data_from_store
from astra.backtest.engine import Strategy
from astra.backtest.metrics import drawdown
from astra.backtest.strategies import BuyAndHold, CrossSectionalMomentum, MovingAverageTrend
from astra.dashboard import common, data, theme
from astra.dashboard.views.market_data import universe_symbols

TITLE, ICON = "Equity backtests", "⏱️"


def render() -> None:
    st.title("Equity backtests")
    common.hypothetical_banner("Backtest results")
    url, sid = common.require_snapshot()
    syms, cutoff = universe_symbols(url, sid)
    if not syms:
        st.info("The snapshot has no securities.")
        return
    universe = st.multiselect("Universe", syms, syms[: min(20, len(syms))])
    bench = st.selectbox("Benchmark", syms, index=syms.index("SPY") if "SPY" in syms else 0)
    kind = st.selectbox("Strategy (examples, not recommendations)",
                        ["Cross-sectional momentum", "Moving-average trend", "Buy and hold"])
    c1, c2, c3 = st.columns(3)
    strat: Strategy
    if kind == "Cross-sectional momentum":
        strat = CrossSectionalMomentum(c1.number_input("Lookback", 21, 504, 252), c2.number_input("Skip", 0, 63, 21),
                                       c3.number_input("Top N", 1, 50, min(5, max(1, len(universe)))))
    elif kind == "Moving-average trend":
        strat = MovingAverageTrend(c1.number_input("Fast", 5, 200, 50), c2.number_input("Slow", 20, 400, 200))
    else:
        strat = BuyAndHold(tuple(universe))
    c4, c5, c6 = st.columns(3)
    years = c4.slider("Years", 1, 20, 5)
    rebalance = c5.number_input("Rebalance every (sessions)", 1, 252, 21)
    spread = c6.number_input("Half-spread (bps, assumption)", 0.0, 100.0, 5.0)
    if not universe or not st.button("Run backtest"):
        return
    start = pd.Timestamp(cutoff.date()) - pd.DateOffset(years=years)
    with data.session(url) as s:
        md = market_data_from_store(data.store(s, sid), start, pd.Timestamp(cutoff.date()),
                                    symbols=sorted(set(universe) | {bench}))
    cfg = BacktestConfig(rebalance_every=int(rebalance), costs=CostModel(half_spread_bps=spread))
    warm = min(260, len(md.sessions) // 3)
    res = run_backtest(strat, md, cfg, start=warm)
    bcol = md.col(bench)
    bret = pd.Series(md.adjusted_close_as_of(len(md.sessions) - 1)[:, bcol], index=md.sessions).pct_change()
    perf = performance(res.equity, res.trades, benchmark=bret, weights=res.weights)
    for w in res.warnings:
        st.warning(w)
    fig = go.Figure()
    theme.line(fig, res.equity.index, res.equity / res.equity.iloc[0], f"{strat.name} (net of costs)", 0)
    b = (1 + bret.loc[res.equity.index].fillna(0)).cumprod()
    theme.line(fig, b.index, b / b.iloc[0], f"{bench} buy and hold", 1)
    st.plotly_chart(theme.style(fig, title="Growth of 1 (hypothetical)", y_title="value"), use_container_width=True)
    dd = drawdown(res.equity)
    fig2 = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line={"color": theme.SERIES[0], "width": 1}))
    st.plotly_chart(theme.style(fig2, title="Drawdown", y_title="from peak", height=240, legend=False),
                    use_container_width=True)
    st.dataframe(pd.Series(perf, name="value").astype(str), use_container_width=True)
    with st.expander("Cost sensitivity"):
        st.dataframe(cost_sensitivity(strat, md, cfg, start=warm), hide_index=True, use_container_width=True)
    with st.expander("Trades and events"):
        st.dataframe(res.trades, use_container_width=True, hide_index=True)
        st.dataframe(res.events, use_container_width=True, hide_index=True)
    common.source_caption(f"{res.data_source} · costs {cfg.costs.describe()}")
