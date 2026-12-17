import pandas as pd
import pytest

from astra.core.calendar import is_session, offset_sessions, sessions
from astra.core.hashing import hash_config, hash_frame


def test_nyse_sessions_skip_holidays():
    s = sessions("2025-11-26", "2025-12-01")
    # Thanksgiving 2025-11-27 is closed; 11-28 is a half day but still a session; 29-30 weekend.
    assert list(s.strftime("%Y-%m-%d")) == ["2025-11-26", "2025-11-28", "2025-12-01"]
    assert not is_session("2025-12-25")


def test_offset_sessions():
    assert offset_sessions("2025-11-26", 1) == pd.Timestamp("2025-11-28")
    assert offset_sessions("2025-12-01", -2) == pd.Timestamp("2025-11-26")
    with pytest.raises(ValueError):
        offset_sessions("2025-11-27", 1)


def test_config_hash_is_key_order_independent():
    assert hash_config({"a": 1, "b": [1, 2]}) == hash_config({"b": [1, 2], "a": 1})
    assert hash_config({"a": 1}) != hash_config({"a": 2})


def test_frame_hash_sensitive_to_values():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    df2 = df.copy()
    df2.loc[1, "x"] = 2.0000001
    assert hash_frame(df) == hash_frame(df.copy())
    assert hash_frame(df) != hash_frame(df2)
