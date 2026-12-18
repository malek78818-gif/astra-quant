from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.dashboard import common, data, theme
from astra.options import MarketInputs, analyse_chain, parity_table
from astra.options.features import chain_features
from astra.options.surface import atm_iv, expected_move, smile

TITLE, ICON = "Options analytics", "🧷"


def render() -> None:
    st.title("Options analytics")
    url, sid = common.require_snapshot()
    with data.session(url) as s:
        unds = data.option_underlyings(s)
    if not unds:
        st.info("No option quotes stored yet. Run `astra ingest options ...` with Theta Terminal running.")
        return
    c1, c2 = st.columns(2)
    und = c1.selectbox("Underlying", unds)
    with data.session(url) as s:
        dates = data.option_dates(s, und)
    if not dates:
        st.info("No quote dates.")
        return
    day = c2.selectbox("Date", dates[::-1], format_func=lambda d: f"{d:%Y-%m-%d}")
    c3, c4, c5 = st.columns(3)
    rate = c3.number_input("Risk-free rate (continuous)", value=0.0, step=0.0025, format="%.4f")
    rate_src = c4.text_input("Rate source (required)", "")
    american = c5.checkbox("American exercise", value=True)
    if not rate_src.strip():
        st.info("Enter where the rate comes from (for example 'Treasury 3M CMT on this date'). "
                "No rate provider is connected, and the value is stored with every result.")
        return
    with data.session(url) as s:
        st_ = data.store(s, sid)
        chain = st_.option_chain(und, pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=23))
    if chain.empty:
        st.info("No chain visible in this snapshot for that date.")
        return
    chain = chain.rename(columns={"option_right": "right"})
    with st.spinner("Solving implied volatilities"):
        a = analyse_chain(chain, MarketInputs(rate, rate_src), american=american, spread_ivs=False)
    feats = chain_features(a)
    cols = st.columns(4)
    for col, k in zip(cols, ["atm_iv_30d", "iv_term_slope", "skew_25d", "expected_move_pct"], strict=True):
        v = feats.get(k)
        col.metric(k, "n/a" if v is None or pd.isna(v) else f"{v:.2%}" if "pct" in k or "iv" in k else f"{v:.3f}")
    term = atm_iv(a)
    if not term.empty:
        fig = go.Figure(go.Scatter(x=term["t"] * 365, y=term["atm_iv"], mode="lines+markers",
                                   marker={"size": 8, "color": theme.SERIES[0]}, line={"color": theme.SERIES[0]},
                                   hovertemplate="%{x:.0f} days: %{y:.1%}<extra></extra>"))
        st.plotly_chart(theme.style(fig, title="ATM term structure", x_title="days to expiry", y_title="IV"),
                        use_container_width=True)
    exps = sorted(a["expiry"].unique())[:4]
    fig2 = go.Figure()
    for i, e in enumerate(exps):
        sm = smile(a, e)
        if not sm.empty:
            fig2.add_trace(go.Scatter(x=sm["strike"], y=sm["iv"], name=str(pd.Timestamp(e).date()), mode="lines",
                                      line={"color": theme.SERIES[i], "width": 2}))
    st.plotly_chart(theme.style(fig2, title="Smiles (out-of-the-money quotes, liquid only)", x_title="strike",
                                y_title="IV"), use_container_width=True)
    if exps:
        em = expected_move(a, exps[0])
        st.caption(f"Expected move to {pd.Timestamp(exps[0]).date()}: straddle {em.get('straddle', float('nan')):.2f}"
                   f", one standard deviation {em.get('one_sd', float('nan')):.2f}")
    pt = parity_table(a, MarketInputs(rate, rate_src))
    if not pt.empty:
        bad = pt[pt["violates_lower"] | pt["violates_upper"]]
        st.caption(f"Put-call parity: {len(bad)} of {len(pt)} strike pairs violate the American bounds at "
                   "executable prices.")
    st.dataframe(a[["expiry", "right", "strike", "bid", "ask", "mid", "iv", "delta", "gamma", "vega", "theta",
                    "flags", "liquid"]], use_container_width=True, hide_index=True)
    common.source_caption(f"snapshot {sid[:8]} · rate {rate} ({rate_src}) · model {a['model'].iloc[0]}")
