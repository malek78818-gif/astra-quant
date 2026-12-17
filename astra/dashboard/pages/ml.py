from __future__ import annotations

from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.core.errors import AstraError
from astra.dashboard import common, data, theme
from astra.dashboard.pages.market_data import universe_symbols
from astra.features import FeatureEngine
from astra.features.engine import panel_from_store_bars
from astra.ml import PurgedWalkForward, forward_targets, reliability, walk_forward_ml

TITLE, ICON = "Machine learning", "🤖"


def build_dataset(url: str, sid: str, symbols: list[str], horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with data.session(url) as s:
        st_ = data.store(s, sid)
        bars = st_.bars(symbols, (st_.cutoff - pd.Timedelta(days=365 * 12)).date(), st_.cutoff.date(),
                        as_of=st_.cutoff, adjustment="total")
    panel = panel_from_store_bars(bars)
    x = FeatureEngine().compute(panel)
    wide = {c: panel.pivot_table(index="session_date", columns="symbol", values=c) for c in ("open", "close", "low")}
    y = forward_targets(wide["open"], wide["close"], wide["low"], horizons=(horizon,))
    return x, y


def render() -> None:
    st.title("Machine learning")
    url = common.require_db()
    with data.session(url) as s:
        reg = data.models(s)
    st.subheader("Model registry")
    if reg.empty:
        st.caption("No registered models.")
    else:
        st.dataframe(reg, use_container_width=True, hide_index=True)
    url, sid = common.require_snapshot()
    syms, _ = universe_symbols(url, sid)
    st.subheader("Walk-forward evaluation")
    chosen = st.multiselect("Symbols", syms, syms[: min(30, len(syms))])
    c1, c2, c3 = st.columns(3)
    horizon = c1.selectbox("Horizon (sessions)", [5, 20, 60], index=1)
    target = c2.selectbox("Target", ["up", "exceed", "adverse", "fwd_ret"])
    models = c3.multiselect("Models", ["logistic", "random_forest", "gbm", "xgboost"], ["logistic", "gbm"])
    if not chosen or not models or not st.button("Run walk-forward"):
        rep = st.session_state.get("ml_report")
        if rep is not None:
            st.caption("Showing the last run from this session.")
            show(rep)
        return
    x, y = build_dataset(url, sid, chosen, horizon)
    task: Literal["classification", "regression"] = "regression" if target == "fwd_ret" else "classification"
    col = f"{target}_{horizon}"
    try:
        with st.spinner("Training inside each fold, predicting the next block"):
            rep = walk_forward_ml(x, y[col], y[f"label_end_{horizon}"], task=task, data_source=f"snapshot:{sid}",
                                  models=tuple("ridge" if (m == "logistic" and task == "regression") else m
                                               for m in models), horizon=horizon,
                                  cv=PurgedWalkForward(min_train_sessions=504, test_sessions=63))
    except AstraError as e:
        st.error(str(e))
        return
    st.session_state["ml_report"] = rep
    st.session_state["ml_targets"] = y
    show(rep)


def show(rep: object) -> None:
    from astra.ml.evaluate import MLReport

    assert isinstance(rep, MLReport)
    for w in rep.warnings:
        st.warning(w)
    st.markdown(f"Target **{rep.target}**, horizon {rep.horizon}, {len(rep.predictions)} out-of-sample rows · "
                f"source `{rep.data_source}`")
    st.dataframe(rep.metrics, use_container_width=True)
    st.markdown("**Against the baseline** (negative loss difference = better; one-sided p-value)")
    st.dataframe(rep.comparisons, use_container_width=True, hide_index=True)
    if not rep.importance.empty:
        imp = rep.importance.groupby("feature")["importance"].mean().sort_values().tail(15)
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker={"color": theme.SERIES[0]}))
        st.plotly_chart(theme.style(fig, title="Permutation importance (last test block)", x_title="loss increase",
                                    height=420), use_container_width=True)
    if rep.task == "classification":
        best = rep.metrics.drop(index=["base_rate"], errors="ignore")["log_loss"].idxmin()
        rel = reliability(rep.predictions[best].to_numpy(), rep.predictions["y"].to_numpy())
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="perfect calibration", mode="lines",
                                 line={"color": "#9c9c9c", "dash": "dot", "width": 1}))
        fig.add_trace(go.Scatter(x=rel["mean_pred"], y=rel["observed"], name=f"{best}", mode="lines+markers",
                                 marker={"size": 8, "color": theme.SERIES[0]}, line={"color": theme.SERIES[0]}))
        st.plotly_chart(theme.style(fig, title="Reliability (out of sample)", x_title="predicted probability",
                                    y_title="observed frequency"), use_container_width=True)
