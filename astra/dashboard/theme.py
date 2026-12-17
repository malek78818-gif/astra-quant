"""Chart styling: one fixed categorical order, recessive axes, thin marks, a single y-axis per chart."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#1757ac"], [0.5, "#efefef"], [1.0, "#c2410c"]]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
SEVERITY_ICON = {"info": "ℹ️ info", "warning": "⚠️ warning", "critical": "⛔ critical"}
SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#ececec"


def style(fig: go.Figure, *, title: str | None = None, y_title: str | None = None, x_title: str | None = None,
          height: int = 380, legend: bool | None = None) -> go.Figure:
    n_traces = len(fig.data)
    fig.update_layout(
        template="plotly_white", height=height, margin={"l": 56, "r": 24, "t": 48 if title else 16, "b": 44},
        title={"text": title, "font": {"size": 15, "color": INK}} if title else None,
        font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": INK_2},
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES, hovermode="x unified",
        showlegend=(n_traces >= 2) if legend is None else legend,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"color": INK_2}},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID, title_text=x_title)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, title_text=y_title)
    fig.update_traces(selector={"type": "scatter"}, line={"width": 2})
    return fig


def line(fig: go.Figure, x: Any, y: Any, name: str, i: int, dash: str | None = None) -> None:
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines",
                             line={"color": SERIES[i % len(SERIES)], "width": 2, "dash": dash}))
