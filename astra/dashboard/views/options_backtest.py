from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.backtest.option_strategies import ExitRules, IronCondorStrategy, PutCreditSpread
from astra.backtest.options_engine import UnderlyingData, chains_from_store, run_options_backtest
from astra.dashboard import common, data, theme
from astra.options import MarketInputs

TITLE, ICON = "Options backtests", "🧾"


def render() -> None:
    st.title("Options backtests")
    common.hypothetical_banner("Options backtest results")
    url, sid = common.require_snapshot()
    with data.session(url) as s:
        unds = data.option_underlyings(s)
    if not unds:
        st.info("No historical option chains stored. Options backtests only run on observed chains.")
        return
    und = st.selectbox("Underlying", unds)
    with data.session(url) as s:
        dates = data.option_dates(s, und)
    if len(dates) < 10:
        st.info(f"Only {len(dates)} chain dates stored for {und}; ingest more history first.")
        return
    kind = st.selectbox("Strategy (example)", ["Put credit spread", "Iron condor"])
    c1, c2, c3, c4 = st.columns(4)
    delta = c1.number_input("Short delta", 0.05, 0.5, 0.25)
    width = c2.number_input("Width", 1.0, 50.0, 5.0)
    rate = c3.number_input("Rate", value=0.0, format="%.4f")
    rate_src = c4.text_input("Rate source (required)")
    rules = ExitRules(st.slider("Profit take (share of credit)", 0.1, 1.0, 0.5),
                      st.slider("Stop loss (multiple of credit)", 0.5, 5.0, 2.0), st.slider("Exit DTE", 0, 21, 7))
    if not rate_src.strip() or not st.button("Run options backtest"):
        return
    market = MarketInputs(rate, rate_src)
    strat = (PutCreditSpread(market, short_delta=delta, width=width, rules=rules) if kind == "Put credit spread"
             else IronCondorStrategy(market, short_delta=delta, width=width, rules=rules))
    with data.session(url) as s:
        st_ = data.store(s, sid)
        chains = chains_from_store(st_, und, pd.DatetimeIndex(dates))
        bars = st_.bars([und], dates[0].date(), dates[-1].date(), as_of=st_.cutoff, adjustment="none")
        acts = st_.corporate_actions([und], st_.cutoff)
    if bars.empty:
        st.info(f"No underlying bars for {und}.")
        return
    ub = bars.set_index(pd.to_datetime(bars["session_date"]))[["open", "close"]]
    div = acts[acts["action_type"].str.contains("dividend")].set_index("ex_date")["amount"] if not acts.empty else None
    spl = acts[acts["action_type"].str.contains("split")].set_index("ex_date")["ratio"] if not acts.empty else None
    und_data = UnderlyingData(ub, pd.to_numeric(div) if div is not None else pd.Series(dtype=float),
                              pd.to_numeric(spl) if spl is not None else pd.Series(dtype=float))
    res = run_options_backtest(strat, chains, und_data, data_source=f"snapshot:{sid}")
    for w in res.warnings:
        st.warning(w)
    fig = go.Figure()
    theme.line(fig, res.equity.index, res.equity, "Equity at mid", 0)
    theme.line(fig, res.liquidation_equity.index, res.liquidation_equity, "Liquidation value (bid/ask)", 1, "dot")
    st.plotly_chart(theme.style(fig, title="Hypothetical equity", y_title="USD"), use_container_width=True)
    st.dataframe(res.trades, use_container_width=True, hide_index=True)
    with st.expander("Fills and events"):
        st.dataframe(res.fills, use_container_width=True, hide_index=True)
        st.dataframe(res.events, use_container_width=True, hide_index=True)
