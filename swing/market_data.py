"""Deterministic market-data quality helpers for the NSE swing scanner."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from typing import Iterable, Optional
from zoneinfo import ZoneInfo
import pandas as pd

OHLCV = ("Open", "High", "Low", "Close", "Volume")

@dataclass(frozen=True)
class DataValidation:
    symbol: str
    source: str
    latest_bar_date: Optional[str]
    expected_session_date: Optional[str]
    fetch_timestamp: str
    adjustment_basis: str
    validation_status: str
    validation_reason: str
    def as_dict(self):
        return asdict(self)

def expected_nse_session(now: datetime, holidays: Iterable[str] = (),
                         close_time: time = time(15, 30),
                         publication_delay_minutes: int = 30) -> date:
    """Latest expected completed NSE session; holidays must come from official calendar."""
    tz = ZoneInfo("Asia/Kolkata")
    local = now.replace(tzinfo=tz) if now.tzinfo is None else now.astimezone(tz)
    holiday_dates = {date.fromisoformat(str(x)) for x in holidays}
    cutoff = datetime.combine(local.date(), close_time, tzinfo=tz) + timedelta(minutes=publication_delay_minutes)
    candidate = local.date() if local >= cutoff else local.date() - timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in holiday_dates:
        candidate -= timedelta(days=1)
    return candidate

def validate_ohlcv(frame: pd.DataFrame) -> tuple[bool, str]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return False, "No price rows"
    missing = [c for c in OHLCV if c not in frame.columns]
    if missing:
        return False, "Missing OHLCV columns: " + ", ".join(missing)
    data = frame.loc[:, list(OHLCV)].copy()
    for col in OHLCV:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data.isna().any().any():
        return False, "OHLCV contains missing or non-numeric values"
    if data.index.has_duplicates:
        return False, "Duplicate candle dates"
    if not data.index.is_monotonic_increasing:
        return False, "Candle dates are not ascending"
    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False, "OHLC prices must be positive"
    if (data["Volume"] < 0).any():
        return False, "Volume cannot be negative"
    if (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)).any():
        return False, "High is below another OHLC value"
    if (data["Low"] > data[["Open", "High", "Close"]].min(axis=1)).any():
        return False, "Low is above another OHLC value"
    return True, "OHLCV checks passed"

def validate_daily_frame(symbol: str, frame: pd.DataFrame, *, now: datetime,
                         minimum_history_bars: int = 220,
                         holidays: Iterable[str] = (), source: str = "yfinance",
                         adjustment_basis: str = "auto_adjusted",
                         require_latest_session: bool = True) -> DataValidation:
    tz = ZoneInfo("Asia/Kolkata")
    local = now.replace(tzinfo=tz) if now.tzinfo is None else now.astimezone(tz)
    expected = expected_nse_session(local, holidays)
    latest = None if frame is None or frame.empty else pd.Timestamp(frame.index[-1]).date()
    def result(status, reason):
        return DataValidation(symbol, source, latest.isoformat() if latest else None,
            expected.isoformat(), local.isoformat(), adjustment_basis, status, reason)
    valid, reason = validate_ohlcv(frame)
    if not valid:
        return result("INVALID", reason)
    if len(frame) < minimum_history_bars:
        return result("INSUFFICIENT_HISTORY", f"{len(frame)} rows; minimum is {minimum_history_bars}")
    if latest is None:
        return result("INVALID", "No latest candle date")
    if latest > expected:
        return result("INVALID", f"Latest bar {latest} is after expected session {expected}")
    if require_latest_session and latest != expected:
        return result("DATA_STALE", f"Latest bar {latest}; expected completed session {expected}")
    return result("VALID", "OHLCV and expected-session checks passed")

def compare_unadjusted_eod(primary: pd.Series, official: pd.Series, *,
                           price_tolerance_pct: float = 0.75,
                           volume_tolerance_pct: float = 2.0) -> tuple[bool, str]:
    """Compare only same-session unadjusted rows; never compare to auto-adjusted candles."""
    fields = ("Open", "High", "Low", "Close", "Volume")
    for field in fields:
        if field not in primary or field not in official:
            return False, f"Missing {field} in one source"
    for field in fields[:4]:
        a, b = float(primary[field]), float(official[field])
        if a <= 0 or b <= 0:
            return False, f"Invalid {field}"
        delta = abs(a-b)/b*100
        if delta > price_tolerance_pct:
            return False, f"{field} discrepancy {delta:.2f}% exceeds tolerance"
    a, b = float(primary["Volume"]), float(official["Volume"])
    if b <= 0:
        return False, "Official volume is not positive"
    delta = abs(a-b)/b*100
    if delta > volume_tolerance_pct:
        return False, f"Volume discrepancy {delta:.2f}% exceeds tolerance"
    return True, "Same-session unadjusted OHLCV cross-check passed"
