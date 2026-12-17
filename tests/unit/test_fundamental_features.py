import numpy as np
import pandas as pd
import pytest

from astra.features.fundamental import fundamental_features


def ny(s):
    return pd.Timestamp(s, tz="America/New_York")


def filings():
    rows = []
    def add(dim, pe, filed, **items):
        for k, v in items.items():
            rows.append({"security_id": 1, "fiscal_period": f"{dim}:{pe}", "period_end": pd.Timestamp(pe),
                         "line_item": k, "value": v, "available_at": ny(filed)})
    add("ART", "2023-03-31", "2023-05-01 16:30", revenue=1000.0, netinc=100.0, gp=400.0, opinc=150.0, fcf=80.0,
        eps=2.0)
    add("ART", "2024-03-31", "2024-05-02 16:30", revenue=1200.0, netinc=150.0, gp=500.0, opinc=200.0, fcf=90.0,
        eps=3.0)
    add("ARQ", "2024-03-31", "2024-05-02 16:30", debt=300.0, equity=600.0, cashneq=50.0, assets=1000.0,
        sharesbas=50.0)
    return pd.DataFrame(rows)


def prices():
    d = pd.bdate_range("2024-04-29", "2024-05-06")
    return pd.DataFrame({"security_id": 1, "session_date": d, "close": 30.0})


def test_filing_used_only_after_it_is_available():
    f = fundamental_features(filings(), prices()).set_index("session_date")
    # Filed 2024-05-02 16:30, after that session's close: first usable on 2024-05-03.
    assert f.loc["2024-05-02", "rev_growth_yoy"] != pytest.approx(0.2)
    assert f.loc["2024-05-03", "rev_growth_yoy"] == pytest.approx(0.2)
    assert f.loc["2024-05-03", "eps_growth_yoy"] == pytest.approx(0.5)
    assert np.isnan(f.loc["2024-04-30", "rev_growth_yoy"])  # no prior-year comparison available yet


def test_margins_leverage_and_valuation():
    f = fundamental_features(filings(), prices()).set_index("session_date").loc["2024-05-06"]
    assert f["gross_margin"] == pytest.approx(500 / 1200)
    assert f["net_margin"] == pytest.approx(150 / 1200)
    assert f["debt_to_equity"] == pytest.approx(0.5)
    mcap = 30.0 * 50.0
    assert f["pe_ttm"] == pytest.approx(mcap / 150)
    assert f["pb"] == pytest.approx(mcap / 600)
    assert f["fcf_yield"] == pytest.approx(90 / mcap)


def test_no_filings_gives_nan_not_zero():
    f = fundamental_features(pd.DataFrame(), prices())
    assert f.drop(columns=["security_id", "session_date"]).isna().all().all()
