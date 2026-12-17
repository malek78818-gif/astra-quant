"""Shared page helpers: connection, snapshot choice, labels."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from astra.dashboard import data


def db_url() -> str | None:
    if "db_url" in st.session_state:
        return str(st.session_state["db_url"])
    url = os.environ.get("ASTRA_DATABASE_URL")
    if url is None:
        try:
            from astra.config.settings import load_settings

            url = load_settings(os.environ.get("ASTRA_CONFIG", "config/default.yaml")).database_url
        except Exception:  # noqa: BLE001 - settings are optional for the dashboard
            url = None
    if url:
        st.session_state["db_url"] = url
    return url


def snapshot_id() -> str | None:
    return st.session_state.get("snapshot_id")


def require_db() -> str:
    url = db_url()
    if not url:
        st.info("No database configured. Set ASTRA_DATABASE_URL and run `astra db upgrade`.")
        st.stop()
    assert url is not None
    return url


def require_snapshot() -> tuple[str, str]:
    url = require_db()
    sid = snapshot_id()
    if not sid:
        st.info("No data snapshot selected. Ingest data, create a snapshot, then pick it in the sidebar. "
                "Nothing is shown until real data exists.")
        st.stop()
    assert sid is not None
    return url, sid


def sidebar() -> None:
    url = db_url()
    st.sidebar.markdown("**ASTRA QUANT** · research only")
    st.sidebar.caption("No brokerage connection. Backtests and paper trades are hypothetical.")
    if not url:
        return
    try:
        with data.session(url) as s:
            snaps = data.snapshots(s)
    except Exception as e:  # noqa: BLE001 - show the problem instead of crashing every page
        st.sidebar.error(f"Database unavailable: {type(e).__name__}")
        return
    if snaps.empty:
        st.sidebar.warning("No snapshots yet.")
        return
    labels = {str(sid): f"{str(sid)[:8]} · cutoff {pd.Timestamp(str(cut)):%Y-%m-%d %H:%M}"
              for sid, cut in zip(snaps["snapshot_id"], snaps["cutoff"], strict=True)}
    current = st.session_state.get("snapshot_id")
    ids = list(labels)
    idx = ids.index(current) if current in ids else 0
    st.session_state["snapshot_id"] = st.sidebar.selectbox("Data snapshot", ids, index=idx,
                                                           format_func=lambda x: labels[x])


def source_caption(label: str) -> None:
    st.caption(f"Data source: {label}")


def hypothetical_banner(what: str = "Results") -> None:
    st.warning(f"{what} are hypothetical simulations on historical data. They are not real trades and not "
               "evidence of future returns.", icon="⚠️")


def show_result(res: Any) -> None:
    """Render a ResearchResult: estimates, diagnostics, assumptions, limitations, warnings."""
    for w in res.warnings:
        st.warning(w)
    st.markdown(f"**{res.question}**  \nObservations: {res.n_obs} · confidence {res.confidence:.0%} · "
                f"source: `{res.data_source}`")
    st.dataframe(res.table(), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Assumptions**")
        st.markdown("\n".join(f"- {a}" for a in res.assumptions))
    with c2:
        st.markdown("**Limitations**")
        st.markdown("\n".join(f"- {a}" for a in res.limitations))
    with st.expander("Diagnostics and inputs"):
        st.json({"inputs": res.inputs, "diagnostics": res.diagnostics}, expanded=False)
