from __future__ import annotations

import pandas as pd
import streamlit as st

from astra.dashboard import common, data

TITLE, ICON = "Overview", "🏠"


def render() -> None:
    st.title("Overview")
    url = common.require_db()
    with data.session(url) as s:
        snaps, bats, issues = data.snapshots(s), data.batches(s), data.dq_issues(s)
        mods, accts = data.models(s), data.paper_accounts(s)
        sid = common.snapshot_id()
        universe = pd.DataFrame()
        if sid:
            pit = data.store(s, sid)
            universe = pit.universe(pit.cutoff)
    open_crit = 0 if issues.empty else int(((issues["severity"] == "critical") & (issues["status"] == "open")).sum())
    c = st.columns(5)
    c[0].metric("Snapshots", len(snaps))
    c[1].metric("Ingest batches", len(bats))
    c[2].metric("Open critical DQ issues", open_crit)
    c[3].metric("Registered models", len(mods))
    c[4].metric("Paper accounts", len(accts))
    if bats.empty:
        st.info("No data has been ingested yet. Run `astra ingest equities ...` with a provider key.")
        return
    st.subheader("Batches by data-quality status")
    st.dataframe(bats.groupby(["dataset", "dq_status"]).size().rename("batches").reset_index(),
                 use_container_width=True, hide_index=True)
    st.subheader("Snapshots")
    st.dataframe(snaps, use_container_width=True, hide_index=True)
    if not universe.empty:
        st.caption(f"Universe in the selected snapshot today: {len(universe)} securities "
                   f"({int(universe['delisted_at'].notna().sum())} later delisted).")
