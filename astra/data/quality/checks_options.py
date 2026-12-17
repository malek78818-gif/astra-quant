"""Data-quality checks for observed option quotes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from astra.core.types import QualityFlag, Severity
from astra.data.quality.model import CheckContext, CheckOutput, DQIssue, QualityCheck


def _local_day(s: pd.Series) -> pd.Series:
    """Exchange-local calendar day (tz-aware stamps are converted to New York time first)."""
    t = pd.to_datetime(s)
    if t.dt.tz is not None:
        t = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    return t.dt.normalize()


def _issue(ctx: CheckContext, rule: str, sev: Severity, rows: pd.DataFrame, msg: str, **details: object) -> DQIssue:
    return DQIssue(
        rule=rule, severity=sev, dataset=ctx.dataset,
        symbol=str(rows["underlying"].iloc[0]) if len(rows) else None,
        start=rows["quote_time"].min() if len(rows) else None,
        end=rows["quote_time"].max() if len(rows) else None,
        n_rows=len(rows), message=msg, details=dict(details),
    )


class OptionDuplicateQuotes:
    rule = "duplicate_timestamp"
    datasets = ("option_quotes",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        dup = df.duplicated(subset=["contract", "quote_time"], keep=False)
        for idx in df.index[dup]:
            out.flag(idx, QualityFlag.DUPLICATE_TIMESTAMP)
        if dup.any():
            out.issues.append(_issue(ctx, self.rule, Severity.CRITICAL, df[dup],
                                     f"{int(dup.sum())} option quotes share a (contract, quote_time) key"))
        return out


class OptionQuoteSanity:
    """Crossed, negative, missing and zero-bid quotes; quotes after expiry."""

    rule = "option_quote_sanity"
    datasets = ("option_quotes",)

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        missing = df[["bid", "ask", "underlying_price"]].isna().any(axis=1)
        negative = (df["bid"] < 0) | (df["ask"] < 0)
        crossed = df["bid"] > df["ask"]
        zero_bid = df["bid"] == 0
        expired = _local_day(df["quote_time"]) > _local_day(df["expiry"])
        bad_right = ~df["right"].astype(str).str.upper().isin({"C", "P", "CALL", "PUT"})
        for mask, bit in ((missing, QualityFlag.MISSING_VALUE), (negative | crossed, QualityFlag.CROSSED_QUOTE),
                          (zero_bid, QualityFlag.ZERO_BID)):
            for idx in df.index[mask]:
                out.flag(idx, bit)
        checks = (
            (missing, "missing_quote_field", Severity.CRITICAL, "quotes missing bid, ask or underlying price"),
            (negative, "negative_quote", Severity.CRITICAL, "quotes with a negative bid or ask"),
            (crossed, "crossed_quote", Severity.CRITICAL, "crossed quotes (bid > ask)"),
            (expired, "quote_after_expiry", Severity.CRITICAL, "quotes timestamped after the contract expired"),
            (bad_right, "invalid_right", Severity.CRITICAL, "rows with an option right other than call/put"),
            (zero_bid, "zero_bid", Severity.INFO, "quotes with a zero bid (no executable sell price)"),
        )
        for mask, rule, sev, label in checks:
            if mask.any():
                out.issues.append(_issue(ctx, rule, sev, df[mask], f"{int(mask.sum())} {label}"))
        return out


class OptionSpreadAndIntrinsic:
    """Wide relative spreads, and asks below intrinsic value (an arbitrage that real quotes rarely show)."""

    rule = "option_spread_intrinsic"
    datasets = ("option_quotes",)
    intrinsic_tol = 0.01  # dollars per share, allows for quote/underlying timestamp mismatch

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        mid = (df["bid"] + df["ask"]) / 2
        rel = (df["ask"] - df["bid"]) / mid.where(mid > 0)
        wide = (rel > ctx.config.max_relative_spread) & (df["bid"] > 0)
        is_call = df["right"].astype(str).str.upper().str.startswith("C")
        intrinsic = np.where(is_call, df["underlying_price"] - df["strike"], df["strike"] - df["underlying_price"])
        intrinsic = np.maximum(intrinsic, 0.0)
        below = (df["ask"] + self.intrinsic_tol < intrinsic) & df["ask"].notna()
        for idx in df.index[wide]:
            out.flag(idx, QualityFlag.WIDE_SPREAD)
        for idx in df.index[below]:
            out.flag(idx, QualityFlag.INTRINSIC_VIOLATION)
        if wide.any():
            out.issues.append(_issue(ctx, "wide_spread", Severity.WARNING, df[wide],
                                     f"{int(wide.sum())} quotes with relative spread above "
                                     f"{ctx.config.max_relative_spread:.0%}"))
        if below.any():
            out.issues.append(_issue(ctx, "ask_below_intrinsic", Severity.WARNING, df[below],
                                     f"{int(below.sum())} quotes with ask below intrinsic value "
                                     "(check quote/underlying timestamp alignment)"))
        return out


class OptionStaleQuotes:
    """Identical bid/ask on consecutive snapshots while the underlying moved materially."""

    rule = "stale_quote"
    datasets = ("option_quotes",)
    underlying_move = 0.01

    def run(self, df: pd.DataFrame, ctx: CheckContext) -> CheckOutput:
        out = CheckOutput()
        n = ctx.config.stale_run_length
        for contract, g in df.sort_values("quote_time", kind="stable").groupby("contract", sort=False):
            if len(g) < n:
                continue
            same = (g["bid"].diff() == 0) & (g["ask"].diff() == 0)
            run_id = (~same).cumsum()
            for _, run in g.groupby(run_id):
                if len(run) < n:
                    continue
                u = run["underlying_price"]
                if u.min() > 0 and (u.max() / u.min() - 1) > self.underlying_move:
                    for idx in run.index:
                        out.flag(idx, QualityFlag.STALE_QUOTE)
                    out.issues.append(_issue(ctx, self.rule, Severity.WARNING, run,
                                             f"{contract}: bid/ask unchanged for {len(run)} snapshots while the "
                                             f"underlying moved {u.max() / u.min() - 1:.1%}", contract=str(contract)))
        return out


OPTION_CHECKS: tuple[QualityCheck, ...] = (
    OptionDuplicateQuotes(), OptionQuoteSanity(), OptionSpreadAndIntrinsic(), OptionStaleQuotes(),
)
