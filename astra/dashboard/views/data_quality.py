from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from astra.dashboard import common, data, theme

TITLE, ICON = "Data quality", "🧪"


def render() -> None:
    st.title("Data quality")
    url = common.require_db()
    with data.session(url) as s:
        bats = data.batches(s)
        issues = data.dq_issues(s)
    if bats.empty:
        st.info("No ingest batches yet.")
        return
    status = st.multiselect("Batch status", ["passed", "warnings", "blocked"], ["warnings", "blocked"])
    shown = bats[bats["dq_status"].isin(status)] if status else bats
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.caption("Blocked batches are stored but cannot enter a snapshot without a recorded override.")
    if issues.empty:
        st.success("No data-quality issues recorded.")
        return
    by_rule = issues.groupby(["rule", "severity"]).size().rename("n").reset_index().sort_values("n")
    fig = go.Figure(go.Bar(x=by_rule["n"], y=by_rule["rule"] + " (" + by_rule["severity"] + ")",
                           orientation="h", marker={"color": theme.SERIES[0]},
                           hovertemplate="%{y}: %{x} issues<extra></extra>"))
    st.plotly_chart(theme.style(fig, title="Issues by rule", x_title="issues",
                                height=max(240, 28 * len(by_rule))), use_container_width=True)
    sev = st.selectbox("Severity", ["all", "critical", "warning", "info"])
    tbl = issues if sev == "all" else issues[issues["severity"] == sev]
    tbl = tbl.assign(severity=tbl["severity"].map(theme.SEVERITY_ICON).fillna(tbl["severity"]))
    st.dataframe(tbl, use_container_width=True, hide_index=True)
