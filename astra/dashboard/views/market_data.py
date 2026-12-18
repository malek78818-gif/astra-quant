from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.dashboard import common, data, theme

TITLE, ICON = "Market data", "📈"


def universe_symbols(url: str, sid: str) -> tuple[list[str], pd.Timestamp]:
    with data.session(url) as s:
        st_ = data.store(s, sid)
        uni = st_.universe(st_.cutoff)
        return sorted(uni["symbol"].unique()), st_.cutoff


def render() -> None:
    st.title("Market data")
    url, sid = common.require_snapshot()
    syms, cutoff = universe_symbols(url, sid)
    if not syms:
        st.info("The snapshot has no securities.")
        return
    c1, c2, c3 = st.columns([2, 2, 2])
    sym = c1.selectbox("Symbol", syms)
    mode = c2.radio("Adjustment", ["none", "split", "total"], index=2, horizontal=True)
    start = c3.date_input("From", (cutoff - pd.Timedelta(days=730)).date())
    with data.session(url) as s:
        st_ = data.store(s, sid)
        bars = st_.bars([sym], start, cutoff.date(), as_of=cutoff, adjustment=mode)
        acts = st_.corporate_actions([sym], cutoff)
    if bars.empty:
        st.info("No bars for this symbol in the window.")
        return
    col = "adj_close" if mode != "none" and "adj_close" in bars else "close"
    fig = go.Figure()
    theme.line(fig, bars["session_date"], bars[col], f"{sym} close ({mode})", 0)
    st.plotly_chart(theme.style(fig, y_title="price", legend=False), use_container_width=True)
    vol = go.Figure(go.Bar(x=bars["session_date"], y=bars["volume"], marker={"color": theme.SERIES[0]},
                           hovertemplate="%{x|%Y-%m-%d}: %{y:,.0f}<extra></extra>"))
    st.plotly_chart(theme.style(vol, y_title="volume (unadjusted)", height=220), use_container_width=True)
    flagged = int((bars["quality_flags"] != 0).sum()) if "quality_flags" in bars else 0
    st.caption(f"{len(bars)} bars · {flagged} carry quality flags · provider {bars['provider'].iloc[0]} · "
               f"snapshot {sid[:8]}")
    st.subheader("Corporate actions known at the cutoff")
    st.dataframe(acts, use_container_width=True, hide_index=True)
    with st.expander("Bars"):
        st.dataframe(bars, use_container_width=True, hide_index=True)
