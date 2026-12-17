from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.core.errors import AstraError
from astra.dashboard import common, data, theme
from astra.dashboard.pages.market_data import universe_symbols
from astra.risk import (
    DEFAULT_SCENARIOS,
    RiskLimits,
    bootstrap_portfolio,
    check_limits,
    concentration,
    filtered_historical_var,
    historical_stress,
    historical_var,
    parametric_var,
)
from astra.signals import SignalEngine, SignalPolicy

TITLE, ICON = "Signals and risk", "🛡️"


def signals_section() -> None:
    st.subheader("Signals")
    rep = st.session_state.get("ml_report")
    y = st.session_state.get("ml_targets")
    if rep is None or y is None or rep.task != "classification":
        st.info("Signals need out-of-sample model history. Run a classification walk-forward on the Machine "
                "learning page first. Until then there is NO SIGNAL by design.")
        return
    p = rep.predictions
    sources = [c for c in p.columns if c not in ("y", "base_rate", "ensemble")]
    h = rep.horizon
    ret = y[f"fwd_ret_{h}"].reindex(p.index)
    hist = p[sources].assign(y=p["y"], fwd_ret=ret.to_numpy(),
                             label_end=y[f"label_end_{h}"].reindex(p.index).to_numpy()).reset_index()
    eng = SignalEngine(hist, sources, SignalPolicy(horizon=h))
    last = hist["session_date"].max()
    today = hist[hist["session_date"] == last]
    rows = []
    for r in today.itertuples():
        sig = eng.signal(r.symbol, last + pd.Timedelta(days=1), {s: getattr(r, s) for s in sources})
        rows.append({"symbol": r.symbol, "direction": sig.direction, "prob_up": sig.prob_up,
                     "agreement": sig.agreement, "expected_return": sig.expected_return,
                     "q05": sig.return_quantiles.get("q05"), "q95": sig.return_quantiles.get("q95"),
                     "reasons": "; ".join(sig.reasons)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Signals are research views from out-of-sample history, not orders.")


def render() -> None:
    st.title("Signals and risk")
    signals_section()
    st.subheader("Portfolio risk")
    url, sid = common.require_snapshot()
    syms, _ = universe_symbols(url, sid)
    chosen = st.multiselect("Holdings", syms, syms[: min(5, len(syms))], key="risk_syms")
    if not chosen:
        return
    w = pd.Series({s: st.number_input(f"Weight {s}", -1.0, 1.0, round(1 / len(chosen), 4), key=f"w_{s}")
                   for s in chosen})
    with data.session(url) as s:
        px = data.adjusted_panel(s, sid, chosen, days=365 * 20)
    if px.empty:
        st.info("No prices for these holdings.")
        return
    rets = px.pct_change().dropna(how="all")
    port = (rets[chosen].fillna(0) @ w).dropna()
    c = st.columns(4)
    try:
        hv, hes = historical_var(port)
        pv, _ = parametric_var(port, cornish_fisher=True)
        fv, _, sig = filtered_historical_var(port)
        c[0].metric("Historical VaR 99% (1d)", f"{hv:.2%}")
        c[1].metric("Expected shortfall 99%", f"{hes:.2%}")
        c[2].metric("Cornish-Fisher VaR 99%", f"{pv:.2%}")
        c[3].metric("Filtered HS VaR 99%", f"{fv:.2%}", help=f"current daily vol forecast {sig:.2%}")
        sim = bootstrap_portfolio(rets[chosen].fillna(0), w, horizon=21, n_paths=5000)
        fig = go.Figure(go.Histogram(x=sim.pnl, nbinsx=60, marker={"color": theme.SERIES[0]}))
        st.plotly_chart(theme.style(fig, title="Simulated 21-day returns (block bootstrap, simulated)",
                                    x_title="return", y_title="paths", height=300), use_container_width=True)
        st.caption(f"21-day VaR 99%: {sim.var[0.99]:.2%} · ES 99%: {sim.es[0.99]:.2%} · "
                   f"P(loss > 10%): {sim.prob_loss_over[0.10]:.1%}")
    except AstraError as e:
        st.info(str(e))
    st.markdown("**Historical stress windows** (assets without data in a window are listed, never zeroed)")
    st.dataframe(historical_stress(w * 1_000_000, px, DEFAULT_SCENARIOS), use_container_width=True,
                 hide_index=True)
    st.markdown("**Concentration and limits**")
    st.json(concentration(w))
    st.dataframe(check_limits(w, RiskLimits(), var_99=hv if "hv" in locals() else None),
                 use_container_width=True, hide_index=True)
