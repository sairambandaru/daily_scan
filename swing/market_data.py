"""NSE daily OHLCV validation helpers for the swing scanner."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo
import pandas as pd

OHLCV = ("Open", "High", "Low", "Close", "Volume")
IST = ZoneInfo("Asia/Kolkata")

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

def normalize_ohlcv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one ticker's flat, canonical OHLCV columns."""
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame()
    result = frame.copy()
    if isinstance(result.columns, pd.MultiIndex):
        selected = []
        for idx, col in enumerate(result.columns):
            parts = [str(p).strip().lower() for p in col]
            matches = [name for name in OHLCV if name.lower() in parts]
            if len(matches) == 1:
                selected.append((idx, matches[0]))
        if len(selected) != 5:
            return pd.DataFrame(index=result.index)
        result = result.iloc[:, [idx for idx, _ in selected]].copy()
        result.columns = [name for _, name in selected]
    else:
        rename = {}
        for col in result.columns:
            match = next((name for name in OHLCV if str(col).strip().lower() == name.lower()), None)
            if match:
                rename[col] = match
        result = result.rename(columns=rename)
    if result.columns.duplicated().any():
        return pd.DataFrame(index=result.index)
    return result

def _local_datetime(now: datetime) -> datetime:
    return now.replace(tzinfo=IST) if now.tzinfo is None else now.astimezone(IST)

def load_holidays(path: str | Path) -> tuple[set[date], bool, str]:
    """Read date,description CSV. Empty/missing calendars are unconfigured."""
    calendar_path = Path(path)
    if not calendar_path.is_file():
        return set(), False, f"Holiday calendar file missing: {calendar_path}"
    try:
        frame = pd.read_csv(calendar_path)
        if "date" not in frame.columns:
            return set(), False, "Holiday calendar is missing the 'date' column"
        dates = {date.fromisoformat(v.strip()[:10]) for v in frame["date"].dropna().astype(str) if v.strip()}
        if not dates:
            return set(), False, "Holiday calendar has no holiday dates"
        return dates, True, "Holiday calendar loaded"
    except Exception as exc:
        return set(), False, f"Holiday calendar could not be read: {type(exc).__name__}: {exc}"

def expected_nse_session(now: datetime, holidays: Iterable[date | str] = (),
                         close_time: time = time(15, 30),
                         publication_delay_minutes: int = 30) -> date:
    """Latest completed weekday NSE session, adjusted for supplied holidays."""
    local = _local_datetime(now)
    holiday_dates = {x if isinstance(x, date) else date.fromisoformat(str(x)[:10]) for x in holidays}
    cutoff = datetime.combine(local.date(), close_time, tzinfo=IST) + timedelta(minutes=publication_delay_minutes)
    candidate = local.date() if local >= cutoff else local.date() - timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in holiday_dates:
        candidate -= timedelta(days=1)
    return candidate

def validate_ohlcv(frame: pd.DataFrame) -> tuple[bool, str]:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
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
                         holidays: Iterable[date | str] = (),
                         holiday_calendar_configured: bool = True,
                         require_holiday_calendar: bool = True,
                         source: str = "yfinance",
                         adjustment_basis: str = "auto_adjusted",
                         require_latest_session: bool = True,
                         publication_delay_minutes: int = 30) -> DataValidation:
    local = _local_datetime(now)
    latest = None if frame is None or frame.empty else pd.Timestamp(frame.index[-1]).date()
    expected = expected_nse_session(local, holidays, publication_delay_minutes=publication_delay_minutes)
    def result(status, reason):
        return DataValidation(symbol, source, latest.isoformat() if latest else None,
            expected.isoformat(), local.isoformat(), adjustment_basis, status, reason)
    if require_holiday_calendar and not holiday_calendar_configured:
        return result("CALENDAR_UNVERIFIED", "NSE holiday calendar is missing or empty; session validation is fail-closed")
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
    return result("VALID", "OHLCV and expected NSE session checks passed")
