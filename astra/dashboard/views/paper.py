from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from astra.dashboard import common, data, theme
from astra.paper import LABEL, FramePriceSource, PaperLedger
from astra.paper.ledger import StorePriceSource

TITLE, ICON = "Paper trading", "📒"
EMPTY = pd.DataFrame(columns=["symbol", "session_date", "open", "close", "volume"])


def render() -> None:
    st.title("Paper trading")
    st.warning(LABEL, icon="⚠️")
    url = common.require_db()
    with data.session(url) as s:
        accts = data.paper_accounts(s)
    with st.expander("Open a hypothetical account"):
        name = st.text_input("Name")
        cash = st.number_input("Starting cash (hypothetical)", 1_000.0, 1e9, 100_000.0)
        bench = st.text_input("Benchmark", "SPY")
        if st.button("Open account") and name:
            with data.session(url) as s:
                PaperLedger.open_account(s, name, cash, benchmark=bench or None)
                s.commit()
            st.rerun()
    if accts.empty:
        st.info("No paper accounts yet.")
        return
    aid: str = st.selectbox("Account", accts["account_id"],
                       format_func=lambda a: accts.set_index("account_id").loc[a, "name"])
    with data.session(url) as s:
        led = PaperLedger(s, aid, FramePriceSource(EMPTY))
        cash, pos = led.state()
        curve, fills = led.equity_curve(), led.fills()
    c = st.columns(3)
    c[0].metric("Cash", f"{cash:,.2f}")
    c[1].metric("Positions", len(pos))
    c[2].metric("Last equity", f"{curve['equity'].iloc[-1]:,.2f}" if not curve.empty else "n/a")
    if not curve.empty:
        fig = go.Figure()
        theme.line(fig, curve["session_date"], curve["equity"], "Paper account (hypothetical)", 0)
        if curve["benchmark"].notna().any():
            theme.line(fig, curve["session_date"], curve["benchmark"], "Benchmark buy and hold", 1)
        st.plotly_chart(theme.style(fig, title="Equity", y_title="USD"), use_container_width=True)
    st.dataframe(pd.Series(pos, name="shares"), use_container_width=True)
    with st.expander("Record an order (fills at the next published open)"):
        sym = st.text_input("Symbol")
        qty = st.number_input("Shares (negative to sell)", value=0.0, step=1.0)
        decided = st.date_input("Decision date")
        if st.button("Record order") and sym and qty:
            with data.session(url) as s:
                PaperLedger(s, aid, FramePriceSource(EMPTY)).create_order(sym, qty, decided, reason="dashboard")
                s.commit()
            st.success("Order recorded (hypothetical).")
    sid = common.snapshot_id()
    with st.expander("Process a session"):
        day = st.date_input("Session", key="paper_day")
        if st.button("Process") and sid:
            with data.session(url) as s:
                try:
                    out = PaperLedger(s, aid, StorePriceSource(data.store(s, sid))).process(day)
                    s.commit()
                    st.json(out)
                except ValueError as e:
                    st.error(str(e))
    st.subheader("Fills, splits and dividends")
    st.dataframe(fills, use_container_width=True, hide_index=True)
