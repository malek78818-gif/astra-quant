"""NYSE trading calendar helpers (sessions, half days, trading-day offsets)."""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


@lru_cache(maxsize=4)
def _calendar(name: str = "XNYS") -> xcals.ExchangeCalendar:
    return xcals.get_calendar(name)


def sessions(start: date | str, end: date | str, calendar: str = "XNYS") -> pd.DatetimeIndex:
    """All trading sessions in [start, end], tz-naive dates."""
    cal = _calendar(calendar)
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    s = max(s, cal.first_session)
    e = min(e, cal.last_session)
    if s > e:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(cal.sessions_in_range(s, e)).tz_localize(None)


def is_session(d: date | str, calendar: str = "XNYS") -> bool:
    return bool(_calendar(calendar).is_session(pd.Timestamp(d)))


def offset_sessions(d: date | str, n: int, calendar: str = "XNYS") -> pd.Timestamp:
    """The session n trading days after (n>0) or before (n<0) session d."""
    cal = _calendar(calendar)
    ts = pd.Timestamp(d)
    if not cal.is_session(ts):
        raise ValueError(f"{ts.date()} is not a {calendar} session")
    out: pd.Timestamp = pd.Timestamp(cal.session_offset(ts, n)).tz_localize(None)
    return out


def calendar_bounds(calendar: str = "XNYS") -> tuple[pd.Timestamp, pd.Timestamp]:
    cal = _calendar(calendar)
    return pd.Timestamp(cal.first_session).tz_localize(None), pd.Timestamp(cal.last_session).tz_localize(None)
