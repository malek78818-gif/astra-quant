from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.core.errors import AstraError
from astra.dashboard import common, data, theme
from astra.dashboard.pages.market_data import universe_symbols
from astra.research import (
    bayesian_mean_return,
    engle_granger,
    garch_study,
    markov_regimes,
    mean_reversion_study,
    pairs_study,
    time_series_momentum,
)

TITLE, ICON = "Statistical research", "🔬"
STUDIES = ["Mean reversion", "Time-series momentum", "GARCH volatility", "Markov regimes",
           "Bayesian mean return", "Cointegration (Engle-Granger)", "Pairs (formation / test)"]


def render() -> None:
    st.title("Statistical research")
    url, sid = common.require_snapshot()
    syms, _ = universe_symbols(url, sid)
    if not syms:
        st.info("The snapshot has no securities.")
        return
    study = st.selectbox("Study", STUDIES)
    two = study in STUDIES[5:]
    c1, c2 = st.columns(2)
    a = c1.selectbox("Symbol", syms, key="res_a")
    b = c2.selectbox("Second symbol", [x for x in syms if x != a] or syms, key="res_b") if two else None
    if not st.button("Run study"):
        st.caption("Studies run on total-return adjusted closes from the selected snapshot.")
        return
    with data.session(url) as s:
        px = data.adjusted_panel(s, sid, [a] + ([b] if b else []), days=365 * 12)
    src = f"snapshot:{sid}"
    if px.empty:
        st.info("No prices for this selection.")
        return
    close = px[a].dropna().rename(a)
    rets = np.log(close).diff().dropna().rename(a)
    try:
        if study == "Mean reversion":
            res = mean_reversion_study(close, data_source=src)
        elif study == "Time-series momentum":
            res = time_series_momentum(close, data_source=src)
        elif study == "GARCH volatility":
            res = garch_study(rets, data_source=src, fit_end=rets.index[int(len(rets) * 0.8)])
        elif study == "Markov regimes":
            res = markov_regimes(rets, data_source=src, fit_end=rets.index[int(len(rets) * 0.8)])
        elif study == "Bayesian mean return":
            res = bayesian_mean_return(rets, data_source=src, prior_strength=252)
        elif study.startswith("Cointegration"):
            res = engle_granger(px[[a, b]].dropna(), data_source=src)
        else:
            pair = px[[a, b]].dropna()
            res = pairs_study(pair, data_source=src, formation_end=pair.index[int(len(pair) * 0.7)])
    except AstraError as e:
        st.error(str(e))
        return
    common.show_result(res)
    h = res.history
    if h is not None and not h.empty:
        num = [c for c in h.columns if pd.api.types.is_numeric_dtype(h[c]) and h[c].dtype != bool][:2]
        if num:
            fig = go.Figure()
            theme.line(fig, h.index, h[num[0]], num[0], 0)
            st.plotly_chart(theme.style(fig, title="History", y_title=num[0], legend=False),
                            use_container_width=True)
