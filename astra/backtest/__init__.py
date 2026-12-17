"""Equity backtesting: hypothetical fills on historical data with costs, corporate actions and delistings."""

from astra.backtest.costs import CostModel
from astra.backtest.data import HistoryView, MarketData
from astra.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from astra.backtest.metrics import deflated_sharpe, performance, probabilistic_sharpe
from astra.backtest.walkforward import cost_sensitivity, delay_sensitivity, parameter_sensitivity, walk_forward

__all__ = [
    "BacktestConfig", "BacktestResult", "CostModel", "HistoryView", "MarketData", "cost_sensitivity",
    "deflated_sharpe", "delay_sensitivity", "parameter_sensitivity", "performance", "probabilistic_sharpe",
    "run_backtest", "walk_forward",
]
