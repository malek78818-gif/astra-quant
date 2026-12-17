"""Purged walk-forward splits with an embargo (Lopez de Prado, 2018, ch. 7)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    train: np.ndarray  # integer row positions
    test: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purged: int


@dataclass(frozen=True)
class PurgedWalkForward:
    """Test blocks of ``test_sessions`` sessions after an initial ``min_train_sessions``; training is every
    earlier row (expanding) or the last ``max_train_sessions`` (rolling). Training rows whose label ends on or
    after the test start are purged; ``embargo`` extra sessions before the test start are dropped as well."""

    min_train_sessions: int = 504
    test_sessions: int = 63
    max_train_sessions: int | None = None
    embargo: int = 0

    def split(self, dates: pd.Series, label_end: pd.Series) -> Iterator[Fold]:
        d = pd.to_datetime(dates).to_numpy()
        le = pd.to_datetime(label_end).to_numpy()
        uniq = np.unique(d)
        i = self.min_train_sessions
        while i < len(uniq):
            ts, te = uniq[i], uniq[min(i + self.test_sessions, len(uniq)) - 1]
            lo = uniq[max(0, i - self.max_train_sessions)] if self.max_train_sessions else uniq[0]
            emb_start = uniq[max(0, i - self.embargo)] if self.embargo else ts
            in_window = (d >= lo) & (d < emb_start)
            ok_label = ~(le >= ts) & ~pd.isna(le)
            train = np.nonzero(in_window & ok_label)[0]
            purged = int((in_window & ~ok_label).sum())
            test = np.nonzero((d >= ts) & (d <= te))[0]
            yield Fold(train, test, pd.Timestamp(ts), pd.Timestamp(te), purged)
            i += self.test_sessions
