from datetime import datetime
import pandas as pd
from swing.market_data import expected_nse_session, normalize_ohlcv_frame, validate_daily_frame, validate_ohlcv

def sample(index):
    n = len(index)
    return pd.DataFrame({"Open":[100.0]*n,"High":[102.0]*n,"Low":[99.0]*n,
                         "Close":[101.0]*n,"Volume":[1000]*n}, index=pd.to_datetime(index))

def test_before_close_uses_previous_session():
    now = datetime.fromisoformat("2026-12-30T14:00:00+05:30")
    assert expected_nse_session(now).isoformat() == "2026-12-29"

def test_publication_delay():
    before = datetime.fromisoformat("2026-12-30T15:45:00+05:30")
    after = datetime.fromisoformat("2026-12-30T16:05:00+05:30")
    assert expected_nse_session(before).isoformat() == "2026-12-29"
    assert expected_nse_session(after).isoformat() == "2026-12-30"

def test_holiday_roll_back():
    now = datetime.fromisoformat("2026-12-28T18:30:00+05:30")
    assert expected_nse_session(now, ["2026-12-28"]).isoformat() == "2026-12-25"

def test_stale_session_rejected():
    idx = pd.bdate_range(end="2026-12-29", periods=230)
    result = validate_daily_frame("TEST.NS", sample(idx),
        now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"),
        holiday_calendar_configured=True)
    assert result.validation_status == "DATA_STALE"

def test_empty_calendar_fails_closed():
    idx = pd.bdate_range(end="2026-12-30", periods=230)
    result = validate_daily_frame("TEST.NS", sample(idx),
        now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"),
        holiday_calendar_configured=False)
    assert result.validation_status == "CALENDAR_UNVERIFIED"

def test_current_session_passes_when_calendar_configured():
    idx = pd.bdate_range(end="2026-12-30", periods=230)
    result = validate_daily_frame("TEST.NS", sample(idx),
        now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"),
        holiday_calendar_configured=True)
    assert result.validation_status == "VALID"

def test_bad_ohlc_rejected():
    data = sample(pd.to_datetime(["2026-12-30"]))
    data.loc[:, "High"] = 98
    assert not validate_ohlcv(data)[0]

def test_multiindex_normalization():
    frame = sample(pd.bdate_range(end="2026-12-30", periods=3))
    frame.columns = pd.MultiIndex.from_product([frame.columns, ["TEST.NS"]])
    normalized = normalize_ohlcv_frame(frame)
    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert validate_ohlcv(normalized)[0]

def test_timezone_aware_daily_date_preserved():
    idx = pd.DatetimeIndex(["2026-12-30"], tz="Asia/Kolkata")
    frame = sample(idx)
    result = validate_daily_frame("TEST.NS", frame,
        now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"),
        minimum_history_bars=1, holiday_calendar_configured=True)
    assert result.latest_bar_date == "2026-12-30"
