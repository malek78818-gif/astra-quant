"""Data-quality checks for daily OHLCV bars.

Every check flags rows and emits issues; none of them drops, edits or fills data.
Frames are expected to be validated by ``astra.data.schemas.DAILY_BARS`` first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.core.calendar import calendar_bounds, sessions
from astra.core.types import QualityFlag, Severity
from astra.data.quality.model import CheckContext, CheckOutput, DQIssue, QualityCheck

PRICE_COLS = ("open", "high", "low", "close")

# Common split / reverse-split ratios (new shares per old share).
COMMON_SPLIT_RATIOS = (1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 10.0, 15.0, 20.0, 1 / 2, 1 / 3, 1 / 4, 1 / 5,
                       1 / 8, 1 / 10, 1 / 15, 1 / 20, 1 / 25, 1 / 30, 1 / 50)

SPLIT_TYPES = {"split", "reverse_split", "stock_split"}
DIVIDEND_TYPES = {"dividend", "cash_dividend", "special_dividend"}
# Actions that change vendor-adjusted prices but that Astra does not model yet (reported as warnings).
UNMODELLED_TYPES = {"spinoff", "spinoff_dividend", "spinoffdividend", "rights"}


def _by_symbol(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [(str(sym), g.sort_values("session_date", kind="stable")) for sym, g in df.groupby("symbol", sort=True)]


def _actions_for(ctx: CheckContext, symbol: str, types: set[str]) -> pd.DataFrame:
    ca = ctx.corporate_actions
    if ca is None or ca.empty:
        return pd.DataFrame(columns=["symbol", "action_type", "ex_date", "ratio", "amount"])
    sel = ca[(ca["symbol"] == symbol) & (ca["action_type"].str.lower().isin(types))].copy()
    sel["ex_date"] = pd.to_datetime(sel["ex_date"]).dt.normalize()
    return sel


class DuplicateTimestamps:
    rule = "duplicate_timestamp"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        dup = df.duplicated(subset=["symbol", "session_date"], keep=False)
        for idx in df.index[dup]:
            out.flag(idx, QualityFlag.DUPLICATE_TIMESTAMP)
        for (sym, d), g in df[dup].groupby(["symbol", "session_date"]):
            identical = len(g[list(PRICE_COLS) + ["volume"]].drop_duplicates()) == 1
            out.issues.append(DQIssue(
                rule=self.rule, severity=Severity.CRITICAL, dataset=ctx.dataset, symbol=str(sym),
                start=pd.Timestamp(str(d)), end=pd.Timestamp(str(d)), n_rows=len(g),
                message=f"{len(g)} rows share session {pd.Timestamp(str(d)).date()}"
                        + (" (identical values)" if identical else " (conflicting values)"),
                details={"identical": identical},
            ))
        return out


class MissingValues:
    rule = "missing_value"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        cols = list(PRICE_COLS) + ["volume"]
        mask = df[cols].isna().any(axis=1)
        for idx in df.index[mask]:
            out.flag(idx, QualityFlag.MISSING_VALUE)
        for sym, g in df[mask].groupby("symbol"):
            out.issues.append(DQIssue(
                rule=self.rule, severity=Severity.CRITICAL, dataset=ctx.dataset, symbol=str(sym),
                start=g["session_date"].min(), end=g["session_date"].max(), n_rows=len(g),
                message=f"{len(g)} rows have empty OHLCV fields (left empty, not filled)",
            ))
        return out


class NonSessionDates:
    rule = "non_session_date"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        if df.empty:
            return out
        dates = df["session_date"].dt.normalize()
        lo, hi = calendar_bounds(ctx.calendar)
        in_range = (dates >= lo) & (dates <= hi)
        valid = sessions(dates[in_range].min(), dates[in_range].max(), ctx.calendar) if in_range.any() else []
        bad = in_range & ~dates.isin(valid)
        for idx in df.index[bad]:
            out.flag(idx, QualityFlag.NON_SESSION_DATE)
        for sym, g in df[bad].groupby("symbol"):
            out.issues.append(DQIssue(
                rule=self.rule, severity=Severity.WARNING, dataset=ctx.dataset, symbol=str(sym),
                start=g["session_date"].min(), end=g["session_date"].max(), n_rows=len(g),
                message=f"{len(g)} bars dated on non-trading days ({ctx.calendar})",
                details={"dates": [str(d.date()) for d in g["session_date"].head(20)]},
            ))
        if (~in_range).any():
            out.issues.append(DQIssue(
                rule=self.rule, severity=Severity.INFO, dataset=ctx.dataset,
                n_rows=int((~in_range).sum()),
                message=f"{int((~in_range).sum())} bars fall outside the calendar's coverage and were not checked",
            ))
        return out


class MissingSessions:
    """Sessions absent between a symbol's first and last bar. Gaps are reported, never filled."""

    rule = "missing_sessions"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        for sym, g in _by_symbol(df):
            present = pd.DatetimeIndex(g["session_date"].dt.normalize().unique())
            if len(present) < 2:
                continue
            expected = sessions(present.min(), present.max(), ctx.calendar)
            missing = expected.difference(present)
            if missing.empty:
                continue
            # Flag the last available bar before each gap so downstream returns know they span a gap.
            pos = present.searchsorted(missing) - 1
            before = present[np.unique(pos[pos >= 0])]
            for idx in g.index[g["session_date"].dt.normalize().isin(before)]:
                out.flag(idx, QualityFlag.MISSING_SESSION_AFTER)
            ratio = len(missing) / len(expected)
            sev = Severity.CRITICAL if ratio > 0.05 else Severity.WARNING
            out.issues.append(DQIssue(
                rule=self.rule, severity=sev, dataset=ctx.dataset, symbol=sym,
                start=missing.min(), end=missing.max(), n_rows=len(missing),
                message=f"{len(missing)} of {len(expected)} expected sessions missing ({ratio:.1%})",
                details={"missing": [str(d.date()) for d in missing[:50]], "truncated": len(missing) > 50},
            ))
        return out


class OhlcConsistency:
    rule = "ohlc_inconsistent"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        o, h, low, c = (df[k] for k in PRICE_COLS)
        eps = 1e-9
        bad = (h + eps < pd.concat([o, c, low], axis=1).max(axis=1)) | (
            low - eps > pd.concat([o, c, h], axis=1).min(axis=1))
        bad &= df[list(PRICE_COLS)].notna().all(axis=1)
        for idx in df.index[bad]:
            out.flag(idx, QualityFlag.OHLC_INCONSISTENT)
        for sym, g in df[bad].groupby("symbol"):
            out.issues.append(DQIssue(
                rule=self.rule, severity=Severity.CRITICAL, dataset=ctx.dataset, symbol=str(sym),
                start=g["session_date"].min(), end=g["session_date"].max(), n_rows=len(g),
                message=f"{len(g)} bars where high/low do not bound open/close",
            ))
        return out


class NonPositiveValues:
    rule = "non_positive_value"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        px_bad = (df[list(PRICE_COLS)] <= 0).any(axis=1)
        vol_bad = df["volume"] < 0
        for idx in df.index[px_bad]:
            out.flag(idx, QualityFlag.NON_POSITIVE_PRICE)
        for idx in df.index[vol_bad]:
            out.flag(idx, QualityFlag.NEGATIVE_VOLUME)
        for label, mask in (("non-positive prices", px_bad), ("negative volume", vol_bad)):
            for sym, g in df[mask].groupby("symbol"):
                out.issues.append(DQIssue(
                    rule=self.rule, severity=Severity.CRITICAL, dataset=ctx.dataset, symbol=str(sym),
                    start=g["session_date"].min(), end=g["session_date"].max(), n_rows=len(g),
                    message=f"{len(g)} bars with {label}",
                ))
        return out


class StalePrices:
    """Runs of identical OHLC bars across consecutive sessions (a frozen or forward-filled feed)."""

    rule = "stale_price"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        n = ctx.config.stale_run_length
        for sym, g in _by_symbol(df):
            px = g[list(PRICE_COLS)]
            same = (px.diff().abs().fillna(np.inf).max(axis=1) == 0).to_numpy()
            # run id increments whenever the bar differs from the previous one
            run_id = np.cumsum(~same)
            lengths = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
            stale = lengths >= n
            if not stale.any():
                continue
            for idx in g.index[stale]:
                out.flag(idx, QualityFlag.STALE_PRICE)
            for rid in np.unique(run_id[stale]):
                rows = g[run_id == rid]
                zero_vol = bool((rows["volume"] == 0).all())
                out.issues.append(DQIssue(
                    rule=self.rule, severity=Severity.WARNING, dataset=ctx.dataset, symbol=sym,
                    start=rows["session_date"].min(), end=rows["session_date"].max(), n_rows=len(rows),
                    message=f"{len(rows)} consecutive identical bars" + (" with zero volume" if zero_vol else ""),
                    details={"zero_volume": zero_vol},
                ))
        return out


def _nearest_split_ratio(price_ratio: float, tol: float) -> float | None:
    """Return the common split ratio within ``tol`` (relative) of price_ratio = prev_close / close."""
    for r in COMMON_SPLIT_RATIOS:
        if abs(price_ratio / r - 1.0) <= tol:
            return r
    return None


class AbnormalReturns:
    """Robust (median/MAD) z-score outliers, plus split-like jumps with no recorded corporate action."""

    rule = "abnormal_return"
    datasets = ("daily_bars",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        cfg = ctx.config
        for sym, g in _by_symbol(df):
            g = g[g["close"] > 0]
            if len(g) < 3:
                continue
            close = g["close"].to_numpy(dtype=float)
            dates = g["session_date"].dt.normalize().to_numpy()
            r = np.diff(np.log(close))
            med = np.median(r)
            mad = 1.4826 * np.median(np.abs(r - med))
            scale = mad if mad > 0 else (np.std(r) or 1.0)
            z = (r - med) / scale
            actions = _actions_for(ctx, sym, SPLIT_TYPES | DIVIDEND_TYPES)
            explained_dates = set(pd.DatetimeIndex(actions["ex_date"]).to_numpy())
            splits = _actions_for(ctx, sym, SPLIT_TYPES)
            split_dates = set(pd.DatetimeIndex(splits["ex_date"]).to_numpy())
            for i in np.where((np.abs(z) > cfg.abnormal_return_mad_z) & (np.abs(r) > cfg.abnormal_return_min_abs))[0]:
                idx = g.index[i + 1]
                d = pd.Timestamp(dates[i + 1])
                ratio = close[i] / close[i + 1]
                split_like = _nearest_split_ratio(ratio, cfg.split_ratio_tolerance)
                if dates[i + 1] in split_dates:
                    continue  # a recorded split explains it (the adjustment check verifies the factor)
                if split_like is not None:
                    out.flag(idx, QualityFlag.UNEXPLAINED_SPLIT_LIKE_MOVE)
                    out.issues.append(DQIssue(
                        rule="unexplained_split_like_move", severity=Severity.CRITICAL, dataset=ctx.dataset,
                        symbol=sym, start=d, end=d, n_rows=1,
                        message=f"Price ratio {ratio:.4f} matches a {split_like:g}:1 split, but no split is recorded",
                        details={"price_ratio": ratio, "matched_ratio": split_like, "log_return": float(r[i])},
                    ))
                else:
                    out.flag(idx, QualityFlag.ABNORMAL_RETURN)
                    out.issues.append(DQIssue(
                        rule=self.rule, severity=Severity.WARNING, dataset=ctx.dataset, symbol=sym,
                        start=d, end=d, n_rows=1,
                        message=f"Log return {r[i]:+.3f} (robust z {z[i]:+.1f})"
                                + (" on a recorded dividend ex-date" if dates[i + 1] in explained_dates else ""),
                        details={"log_return": float(r[i]), "robust_z": float(z[i])},
                    ))
        return out


class AdjustmentConsistency:
    """Reconcile vendor adjusted closes with unadjusted closes and recorded corporate actions.

    For backward-adjusted series the factor f_t = adj_close_t / close_t must stay constant except
    across ex-dates, where f_t / f_{t-1} should equal the split ratio (splits) or
    prev_close / (prev_close - dividend) (cash dividends, CRSP convention).
    """

    rule = "adjustment_inconsistent"
    datasets = ("daily_bars",)
    dividend_rel_tol = 5e-3  # vendors differ slightly in dividend-adjustment conventions

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        if "adj_close" not in df.columns:
            return out
        tol = ctx.config.adjustment_tolerance
        for sym, g in _by_symbol(df):
            g = g[(g["close"] > 0) & (g["adj_close"] > 0)]
            if len(g) < 2:
                continue
            f = (g["adj_close"] / g["close"]).to_numpy(dtype=float)
            step = f[1:] / f[:-1]
            dates = g["session_date"].dt.normalize().to_numpy()
            prev_close = g["close"].to_numpy(dtype=float)[:-1]
            step_dates = pd.DatetimeIndex(dates[1:])
            splits = _actions_for(ctx, sym, SPLIT_TYPES)
            split_ratio = splits.groupby("ex_date")["ratio"].prod().astype(float)
            divs = _actions_for(ctx, sym, DIVIDEND_TYPES).groupby("ex_date")["amount"].sum().astype(float)
            unmodelled = set(pd.DatetimeIndex(_actions_for(ctx, sym, UNMODELLED_TYPES)["ex_date"]))
            expected = np.ones(len(step))
            has_split = step_dates.isin(split_ratio.index)
            expected[has_split] *= split_ratio.reindex(step_dates[has_split]).to_numpy()
            has_div = step_dates.isin(divs.index)
            d_amt = divs.reindex(step_dates[has_div]).to_numpy()
            pc = prev_close[has_div]
            div_mult = np.where(pc > d_amt, pc / np.where(pc > d_amt, pc - d_amt, 1.0), np.nan)
            expected[has_div] *= div_mult
            rel_tol = np.where(has_div, max(tol, self.dividend_rel_tol), tol)
            bad = ~(np.abs(step / expected - 1.0) <= rel_tol)  # NaN expectations count as inconsistent
            for i in np.where(bad)[0]:
                d = step_dates[i]
                has_action = bool(has_split[i] or has_div[i])
                explained = d in unmodelled
                out.flag(g.index[i + 1], QualityFlag.ADJUSTMENT_INCONSISTENT)
                out.issues.append(DQIssue(
                    rule=self.rule, severity=Severity.WARNING if explained else Severity.CRITICAL,
                    dataset=ctx.dataset, symbol=sym, start=d, end=d, n_rows=1,
                    message=(f"Adjustment factor changed by x{step[i]:.6f}; expected x{expected[i]:.6f}"
                             + (" (unmodelled action such as a spin-off on this date)" if explained else
                                "" if has_action else " (no corporate action recorded on this date)")),
                    details={"observed_step": float(step[i]), "expected_step": float(expected[i])},
                ))
        return out


BAR_CHECKS: tuple[QualityCheck, ...] = (
    DuplicateTimestamps(), MissingValues(), NonSessionDates(), MissingSessions(), OhlcConsistency(),
    NonPositiveValues(), StalePrices(), AbnormalReturns(), AdjustmentConsistency(),
)
