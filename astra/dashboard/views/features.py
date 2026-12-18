from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.dashboard import common, data, theme
from astra.dashboard.views.market_data import universe_symbols
from astra.features import FeatureEngine
from astra.features.engine import panel_from_store_bars

TITLE, ICON = "Features", "🧮"


def render() -> None:
    st.title("Features")
    eng = FeatureEngine()
    st.dataframe(eng.catalog(), use_container_width=True, hide_index=True)
    url, sid = common.require_snapshot()
    syms, cutoff = universe_symbols(url, sid)
    if not syms:
        st.info("The snapshot has no securities.")
        return
    c1, c2 = st.columns(2)
    sym = c1.selectbox("Symbol", syms, key="feat_sym")
    bench = c2.selectbox("Benchmark (for beta and relative strength)", ["(none)", *syms], key="feat_bench")
    with data.session(url) as s:
        st_ = data.store(s, sid)
        start = (cutoff - pd.Timedelta(days=1100)).date()
        bars = st_.bars([sym], start, cutoff.date(), as_of=cutoff, adjustment="total")
        bb = st_.bars([bench], start, cutoff.date(), as_of=cutoff, adjustment="total") if bench != "(none)" else None
    if bars.empty:
        st.info("No bars for this symbol.")
        return
    panel = panel_from_store_bars(bars)
    bpanel = None
    if bb is not None and not bb.empty:
        bp = panel_from_store_bars(bb)
        bpanel = pd.Series(bp["close"].to_numpy(), index=pd.to_datetime(bp["session_date"]))
    feats = eng.compute(panel, benchmark=bpanel)
    name = st.selectbox("Feature", list(feats.columns))
    ser = feats[name].droplevel("symbol")
    fig = go.Figure()
    theme.line(fig, ser.index, ser.values, name, 0)
    st.plotly_chart(theme.style(fig, y_title=name, legend=False), use_container_width=True)
    st.caption("Each value uses only data up to its own session (checked by the leakage tests).")
