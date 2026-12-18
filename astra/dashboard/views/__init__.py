"""Dashboard pages. Each module exposes ``TITLE``, ``ICON`` and ``render()``."""

from astra.dashboard.views import (
    backtest,
    data_quality,
    features,
    market_data,
    ml,
    options,
    options_backtest,
    overview,
    paper,
    research,
    signals_risk,
)

PAGES = [overview, data_quality, market_data, features, research, options, backtest, options_backtest, ml,
         signals_risk, paper]
