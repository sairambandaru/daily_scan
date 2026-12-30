from datetime import datetime
import pandas as pd
from swing.market_data import expected_nse_session, validate_daily_frame, validate_ohlcv

def sample(index):
    return pd.DataFrame({"Open":[100.0]*len(index),"High":[102.0]*len(index),
        "Low":[99.0]*len(index),"Close":[101.0]*len(index),"Volume":[1000]*len(index)}, index=pd.to_datetime(index))

def test_session_before_close():
    now=datetime.fromisoformat("2026-12-30T14:00:00+05:30")
    assert expected_nse_session(now).isoformat()=="2026-12-29"

def test_session_after_close():
    now=datetime.fromisoformat("2026-12-30T18:30:00+05:30")
    assert expected_nse_session(now).isoformat()=="2026-12-30"

def test_holiday_roll_back():
    now=datetime.fromisoformat("2026-12-28T18:30:00+05:30")
    assert expected_nse_session(now,["2026-12-28"]).isoformat()=="2026-12-25"

def test_stale_session_rejected():
    idx=pd.bdate_range(end="2026-12-29",periods=230)
    result=validate_daily_frame("TEST.NS",sample(idx),now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"))
    assert result.validation_status=="DATA_STALE"

def test_current_session_passes():
    idx=pd.bdate_range(end="2026-12-30",periods=230)
    result=validate_daily_frame("TEST.NS",sample(idx),now=datetime.fromisoformat("2026-12-30T18:30:00+05:30"))
    assert result.validation_status=="VALID"

def test_bad_ohlc_rejected():
    data=sample(pd.to_datetime(["2026-12-30"]))
    data.loc[:,"High"]=98
    assert not validate_ohlcv(data)[0]
