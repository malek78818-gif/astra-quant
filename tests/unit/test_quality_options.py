import pandas as pd

from astra.core.types import QualityFlag
from astra.data.quality import QualityEngine

ENGINE = QualityEngine()


def rules(rep):
    return {i.rule for i in rep.issues}


def flagged(rep, bit):
    return rep.data.index[(rep.data["quality_flags"] & int(bit)) != 0].tolist()


def test_clean_quotes_pass(option_quotes):
    rep = ENGINE.run("option_quotes", option_quotes)
    assert rep.issues == [], [i.message for i in rep.issues]


def test_crossed_and_negative_quotes(option_quotes):
    df = option_quotes.copy()
    df.loc[0, ["bid", "ask"]] = [3.0, 2.5]
    df.loc[1, "bid"] = -0.1
    rep = ENGINE.run("option_quotes", df)
    assert {"crossed_quote", "negative_quote"} <= rules(rep)
    assert flagged(rep, QualityFlag.CROSSED_QUOTE) == [0, 1]
    assert not rep.passed


def test_zero_bid_is_informational(option_quotes):
    df = option_quotes.copy()
    df.loc[2, "bid"] = 0.0
    rep = ENGINE.run("option_quotes", df)
    assert "zero_bid" in rules(rep) and rep.passed


def test_wide_spread_and_below_intrinsic(option_quotes):
    df = option_quotes.copy()
    df.loc[3, ["bid", "ask"]] = [0.5, 2.0]
    df.loc[5, ["right", "strike"]] = ["P", 120.0]  # deep ITM put quoted far below intrinsic
    rep = ENGINE.run("option_quotes", df)
    assert 3 in flagged(rep, QualityFlag.WIDE_SPREAD)
    assert 5 in flagged(rep, QualityFlag.INTRINSIC_VIOLATION)


def test_quote_after_expiry(option_quotes):
    df = option_quotes.copy()
    df.loc[0, "expiry"] = pd.Timestamp("2024-02-16")
    assert "quote_after_expiry" in rules(ENGINE.run("option_quotes", df))


def test_stale_quote_while_underlying_moves(option_quotes):
    df = option_quotes.copy()
    c = df["contract"].iloc[0]
    rows = df.index[df["contract"] == c][:6]
    df.loc[rows, ["bid", "ask"]] = [2.0, 2.1]
    df.loc[rows, "underlying_price"] = [100, 101, 102, 103, 104, 105]
    rep = ENGINE.run("option_quotes", df)
    assert "stale_quote" in rules(rep)
    assert set(rows) <= set(flagged(rep, QualityFlag.STALE_QUOTE))


def test_duplicate_option_quotes(option_quotes):
    df = pd.concat([option_quotes, option_quotes.iloc[[0]]], ignore_index=True)
    assert "duplicate_timestamp" in rules(ENGINE.run("option_quotes", df))
