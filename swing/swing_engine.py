"""
Main orchestration engine for the independent swing-trading scanner.

Run from the repository root:
    python swing/swing_engine.py

Optional:
    python swing/swing_engine.py --no-telegram

The engine:
    1. Loads the configured universe, strategy settings, sector profiles,
       and positions.csv.
    2. Downloads daily NSE price history with yfinance in small batches.
    3. Validates history length and basic data freshness.
    4. Calculates indicators and evaluates breakout/pullback candidates.
    5. Checks existing positions for exit-review events.
    6. Applies position sizing and portfolio-risk limits when account equity
       has been configured.
    7. Writes CSV outputs and sends Telegram messages when configured.

No broker orders are submitted. Existing scanner.py is not imported or changed.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml

try:  # Package import, e.g. `python -m swing.swing_engine`
    from .indicators import add_indicators
    from .market_data import load_holidays, normalize_ohlcv_frame, validate_daily_frame
    from .entry_signals import evaluate_entry_signals
    from .exit_signals import evaluate_portfolio_exit_signals
    from .risk_management import calculate_position_size
    from .sector_classifier import (
        load_universe,
        load_sector_profiles,
        validate_sector_profiles,
        build_stock_profile,
    )
except ImportError:  # Script import, e.g. `python swing/swing_engine.py`
    from indicators import add_indicators
    from market_data import load_holidays, normalize_ohlcv_frame, validate_daily_frame
    from entry_signals import evaluate_entry_signals
    from exit_signals import evaluate_portfolio_exit_signals
    from risk_management import calculate_position_size
    from sector_classifier import (
        load_universe,
        load_sector_profiles,
        validate_sector_profiles,
        build_stock_profile,
    )


POSITION_COLUMNS = [
    "symbol",
    "entry_price",
    "quantity",
    "entry_date",
    "initial_stop",
]

SIGNAL_COLUMNS = [
    "symbol",
    "company_name",
    "sector",
    "market_cap_category",
    "strategy",
    "signal_date",
    "close",
    "entry_reference_price",
    "initial_stop",
    "stop_distance_pct",
    "atr",
    "atr_pct",
    "rsi",
    "volume_ratio",
    "avg_turnover_20_inr",
    "reference_price",
    "extension_from_ema20_pct",
    "reason",
    "risk_status",
    "risk_reason",
    "proposed_quantity",
    "proposed_position_value_inr",
    "proposed_trade_risk_inr",
    "projected_total_initial_risk_inr",
]

EXIT_COLUMNS = [
    "symbol",
    "signal_date",
    "event",
    "priority",
    "entry_price",
    "quantity",
    "initial_stop",
    "last_close",
    "target_price",
    "target_r_multiple",
    "reference_price",
    "same_day_stop_target_ambiguity",
    "execution",
    "reason",
]


class DataQualityError(RuntimeError):
    """Raised when downloaded market data fails configured quality checks."""


def _default_project_root() -> Path:
    current = Path(__file__).resolve().parent
    return current.parent if current.name.lower() == "swing" else current


def _resolve_path(root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    return path if path.is_absolute() else root / path


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML configuration must be a mapping: {path}")
    return loaded


def _configure_logger(log_path: Path, level_name: str = "INFO") -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("swing_scanner")
    logger.setLevel(getattr(logging, str(level_name).upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def _normalise_downloaded_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep OHLCV columns for one ticker, in either yfinance MultiIndex order."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    if isinstance(frame.columns, pd.MultiIndex):
        # A single-symbol download normally has one OHLCV level and one ticker
        # level. The indicators module canonicalises the actual column names.
        frame = frame.copy()
    else:
        frame = frame.copy()

    return frame


def _extract_symbol_frame(
    batch: pd.DataFrame,
    symbol: str,
    batch_symbols: Sequence[str],
) -> pd.DataFrame:
    """Extract one ticker from yfinance's common MultiIndex output layouts."""
    if batch is None or batch.empty:
        return pd.DataFrame()

    if not isinstance(batch.columns, pd.MultiIndex):
        if len(batch_symbols) == 1:
            return _normalise_downloaded_frame(batch)
        return pd.DataFrame()

    level0 = [str(value) for value in batch.columns.get_level_values(0)]
    level1 = [str(value) for value in batch.columns.get_level_values(1)]

    if symbol in level0:
        extracted = batch[symbol]
    elif symbol in level1:
        extracted = batch.xs(symbol, axis=1, level=1)
    else:
        # yfinance can normalise ticker labels to upper case.
        upper_symbol = symbol.upper()
        if upper_symbol in level0:
            extracted = batch[upper_symbol]
        elif upper_symbol in level1:
            extracted = batch.xs(upper_symbol, axis=1, level=1)
        else:
            return pd.DataFrame()

    if isinstance(extracted, pd.Series):
        return pd.DataFrame()
    return _normalise_downloaded_frame(extracted)


def download_market_data(
    symbols: Sequence[str],
    data_config: Mapping[str, Any],
    logger: logging.Logger,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """
    Download daily history in batches. Missing symbols are recorded as errors.

    yfinance is an unofficial data source. The engine checks for missing,
    short, and stale histories but cannot guarantee exchange-grade accuracy.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is not installed. Install dependencies from requirements.txt."
        ) from exc

    unique_symbols = list(dict.fromkeys(str(item).strip() for item in symbols if str(item).strip()))
    if not unique_symbols:
        return {}, {}

    period = str(data_config.get("history_period", "2y"))
    interval = "1d"
    auto_adjust = bool(data_config.get("auto_adjust", True))
    timeout = int(data_config.get("timeout_seconds", 20))
    retries = max(1, int(data_config.get("retries", 3)))
    retry_delay = max(0.0, float(data_config.get("retry_delay_seconds", 2)))
    batch_size = max(1, int(data_config.get("batch_size", 25)))
    pause_between_batches = max(0.0, float(data_config.get("pause_between_batches_seconds", 1)))

    market_data: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    for offset in range(0, len(unique_symbols), batch_size):
        batch_symbols = unique_symbols[offset : offset + batch_size]
        downloaded = pd.DataFrame()
        last_error: Optional[str] = None

        for attempt in range(1, retries + 1):
            try:
                downloaded = yf.download(
                    tickers=batch_symbols,
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    auto_adjust=auto_adjust,
                    progress=False,
                    threads=True,
                    timeout=timeout,
                )
                if downloaded is not None and not downloaded.empty:
                    last_error = None
                    break
                last_error = "yfinance returned an empty batch"
            except Exception as exc:  # provider/network errors are isolated per batch
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < retries:
                time.sleep(retry_delay * attempt)

        if downloaded is None or downloaded.empty:
            for symbol in batch_symbols:
                errors[symbol] = last_error or "No price data returned"
            logger.warning(
                "Download batch failed for %s: %s",
                ", ".join(batch_symbols),
                last_error,
            )
            continue

        for symbol in batch_symbols:
            ticker_frame = _extract_symbol_frame(downloaded, symbol, batch_symbols)
            if ticker_frame.empty:
                errors[symbol] = "Ticker missing from yfinance batch response"
            else:
                market_data[symbol] = ticker_frame

        if pause_between_batches:
            time.sleep(pause_between_batches)

    return market_data, errors


def _load_positions(path: Path) -> pd.DataFrame:
    """Load the user's position ledger, or return an empty schema."""
    if not path.exists() or path.stat().st_size == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=POSITION_COLUMNS).to_csv(path, index=False)
        return pd.DataFrame(columns=POSITION_COLUMNS)

    positions = pd.read_csv(path, dtype={"symbol": str})
    if positions.empty and not set(POSITION_COLUMNS).issubset(positions.columns):
        return pd.DataFrame(columns=POSITION_COLUMNS)

    missing = [column for column in POSITION_COLUMNS if column not in positions.columns]
    if missing:
        raise ValueError(
            f"positions.csv is missing required columns: {', '.join(missing)}"
        )

    positions["symbol"] = positions["symbol"].astype(str).str.strip().str.upper()
    positions = positions.loc[
        positions["symbol"].ne("") & positions["symbol"].ne("NAN")
    ].copy()
    return positions


def _data_is_fresh(
    frame: pd.DataFrame,
    timezone_name: str,
    max_calendar_age_days: int,
) -> Tuple[bool, str]:
    """Apply a simple calendar-age guard; this is not a full NSE holiday calendar."""
    if frame is None or frame.empty:
        return False, "No price rows"

    latest = pd.Timestamp(frame.index[-1])
    latest_date = latest.date()
    local_today = datetime.now(ZoneInfo(timezone_name)).date()
    age_days = (local_today - latest_date).days

    if age_days < 0:
        return False, f"Latest bar date {latest_date} is in the future"
    if age_days > max_calendar_age_days:
        return False, (
            f"Latest bar is {age_days} calendar days old "
            f"(limit {max_calendar_age_days})"
        )
    return True, f"Latest bar date {latest_date}; age {age_days} calendar days"


def _read_signal_history(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        empty_history = pd.DataFrame(columns=["symbol", "strategy", "signal_date"])
        empty_history.to_csv(path, index=False)
        return empty_history
    try:
        history = pd.read_csv(path, dtype=str)
    except Exception:
        # Preserve a valid empty history file so the workflow cache can store
        # the state even on days with no entry candidates.
        empty_history = pd.DataFrame(columns=["symbol", "strategy", "signal_date"])
        empty_history.to_csv(path, index=False)
        return empty_history

    expected = {"symbol", "strategy", "signal_date"}
    if not expected.issubset(history.columns):
        return pd.DataFrame(columns=["symbol", "strategy", "signal_date"])

    return history


def _apply_signal_cooldown(
    signals: List[Dict[str, Any]],
    history: pd.DataFrame,
    minimum_gap_days: int,
    avoid_repeat: bool,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter duplicate same-day and recent symbol/strategy signals."""
    if not signals:
        return [], 0

    if minimum_gap_days <= 0 and not avoid_repeat:
        return signals, 0

    history_lookup: Dict[Tuple[str, str], List[pd.Timestamp]] = {}
    if not history.empty:
        for _, row in history.iterrows():
            symbol = str(row.get("symbol", "")).upper()
            strategy = str(row.get("strategy", "")).upper()
            try:
                signal_date = pd.Timestamp(row.get("signal_date")).normalize()
            except Exception:
                continue
            if symbol and strategy and not pd.isna(signal_date):
                history_lookup.setdefault((symbol, strategy), []).append(signal_date)

    accepted: List[Dict[str, Any]] = []
    rejected = 0
    for signal in signals:
        key = (str(signal["symbol"]).upper(), str(signal["strategy"]).upper())
        signal_date = pd.Timestamp(signal["signal_date"]).normalize()
        previous_dates = history_lookup.get(key, [])

        is_recent = False
        for previous_date in previous_dates:
            gap = (signal_date - previous_date).days
            if gap <= 0 or (minimum_gap_days > 0 and gap < minimum_gap_days):
                is_recent = True
                break

        if is_recent:
            rejected += 1
            continue

        accepted.append(signal)
        history_lookup.setdefault(key, []).append(signal_date)

    return accepted, rejected


def _safe_write_csv(frame: pd.DataFrame, path: Path, columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        pd.DataFrame(columns=list(columns)).to_csv(path, index=False)
    else:
        # Keep a stable schema while preserving any extra diagnostic columns.
        ordered = list(columns) + [col for col in frame.columns if col not in columns]
        frame.reindex(columns=ordered).to_csv(path, index=False)


def _append_signal_history(
    signals: List[Dict[str, Any]],
    history_path: Path,
) -> None:
    if not signals:
        return

    new_rows = pd.DataFrame(signals)
    if history_path.exists() and history_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(history_path)
        except Exception:
            existing = pd.DataFrame()
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows

    key_columns = ["symbol", "strategy", "signal_date"]
    if set(key_columns).issubset(combined.columns):
        combined = combined.drop_duplicates(subset=key_columns, keep="last")

    history_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(history_path, index=False)


def _send_telegram(
    messages: Sequence[str],
    notification_config: Mapping[str, Any],
    logger: logging.Logger,
) -> Tuple[int, int]:
    """Send plain-text Telegram messages; return (sent, failed)."""
    telegram_cfg = (notification_config.get("telegram", {}) or {})
    if not telegram_cfg.get("enabled", True):
        return 0, 0

    token_env = str(telegram_cfg.get("bot_token_env", "TELEGRAM_BOT_TOKEN"))
    chat_env = str(telegram_cfg.get("chat_id_env", "TELEGRAM_CHAT_ID"))
    token = os.getenv(token_env)
    chat_id = os.getenv(chat_env)

    if not token or not chat_id:
        logger.warning(
            "Telegram is enabled but %s or %s is not set; skipping notifications.",
            token_env,
            chat_env,
        )
        return 0, len(messages)

    sent = 0
    failed = 0
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"

    for message in messages:
        # Stay safely below Telegram's 4096-character text limit.
        chunks = [message[i : i + 3500] for i in range(0, len(message), 3500)] or [""]
        for chunk in chunks:
            try:
                response = requests.post(
                    endpoint,
                    data={"chat_id": chat_id, "text": chunk},
                    timeout=20,
                )
                response.raise_for_status()
                payload = response.json()
                if not payload.get("ok", False):
                    raise RuntimeError(str(payload))
                sent += 1
            except Exception as exc:
                failed += 1
                logger.error("Telegram delivery failed: %s", exc)

    return sent, failed


def _format_entry_message(signal: Mapping[str, Any]) -> str:
    risk_status = str(signal.get("risk_status", "NOT_CONFIGURED"))
    lines = [
        f"SWING {signal.get('strategy')} CANDIDATE",
        f"{signal.get('symbol')} | {signal.get('company_name')}",
        f"Sector: {signal.get('sector')} | Date: {signal.get('signal_date')}",
        f"Close / reference entry: ₹{signal.get('close')}",
        f"Initial stop reference: ₹{signal.get('initial_stop')}",
        f"RSI: {signal.get('rsi')} | ATR%: {signal.get('atr_pct')} "
        f"| Volume ratio: {signal.get('volume_ratio')}",
        f"Reason: {signal.get('reason')}",
    ]

    if risk_status == "APPROVED":
        lines.extend([
            f"Risk check: APPROVED (illustrative sizing only)",
            f"Suggested quantity: {signal.get('proposed_quantity')}",
            f"Estimated position value: ₹{signal.get('proposed_position_value_inr')}",
            f"Estimated initial risk: ₹{signal.get('proposed_trade_risk_inr')}",
        ])
    elif risk_status == "NOT_CONFIGURED":
        lines.append(
            "Risk check: NOT CONFIGURED — account_equity_inr is null; "
            "no quantity has been calculated."
        )
    else:
        lines.append(
            f"Risk check: {risk_status} — {signal.get('risk_reason', '')}"
        )

    lines.append("Signals only. No broker order has been placed.")
    return "\n".join(lines)


def _format_exit_message(event: Mapping[str, Any]) -> str:
    return "\n".join([
        f"POSITION REVIEW: {event.get('event')}",
        f"Symbol: {event.get('symbol')} | Date: {event.get('signal_date')}",
        f"Last close: ₹{event.get('last_close')}",
        f"Initial stop: ₹{event.get('initial_stop')} | Target review: ₹{event.get('target_price')}",
        f"Reason: {event.get('reason')}",
        f"Execution: {event.get('execution')}",
    ])


def _build_telegram_messages(
    entries: List[Dict[str, Any]],
    exits: List[Dict[str, Any]],
    summary: Mapping[str, Any],
    notifications: Mapping[str, Any],
    scan_date: str,
) -> List[str]:
    telegram_cfg = (notifications.get("telegram", {}) or {})
    messages: List[str] = []

    entry_alerts = [
        item for item in entries
        if item.get("risk_status") in {"APPROVED", "NOT_CONFIGURED"}
    ]
    if telegram_cfg.get("send_breakout_signals", True):
        messages.extend(
            _format_entry_message(item)
            for item in entry_alerts
            if item.get("strategy") == "BREAKOUT"
        )
    if telegram_cfg.get("send_pullback_signals", True):
        messages.extend(
            _format_entry_message(item)
            for item in entry_alerts
            if item.get("strategy") == "PULLBACK"
        )
    if telegram_cfg.get("send_exit_reviews", True):
        messages.extend(_format_exit_message(item) for item in exits)

    if telegram_cfg.get("send_daily_summary", True):
        messages.append("\n".join([
            f"SWING SCANNER DAILY SUMMARY — {scan_date}",
            f"Universe symbols: {summary.get('universe_count', 0)}",
            f"Symbols with usable data: {summary.get('usable_data_count', 0)}",
            f"Entry candidates: {summary.get('entry_candidate_count', 0)}",
            f"Risk-approved candidates: {summary.get('risk_approved_count', 0)}",
            f"Risk-rejected candidates: {summary.get('risk_rejected_count', 0)}",
            f"Candidates awaiting account equity: {summary.get('risk_unconfigured_count', 0)}",
            f"Exit-review events: {summary.get('exit_event_count', 0)}",
            f"Data issues: {summary.get('data_issue_count', 0)}",
            f"Signals suppressed by cooldown: {summary.get('cooldown_suppressed_count', 0)}",
            "Signals only. No broker orders have been placed.",
        ]))

    return messages


def run_scan(
    project_root: Optional[str | Path] = None,
    send_telegram: bool = True,
    market_data_override: Optional[Mapping[str, pd.DataFrame]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Run one complete EOD scan and return a machine-readable summary."""
    root = Path(project_root).resolve() if project_root else _default_project_root()

    global_config = _load_yaml(root / "swing" / "swing_config.yaml")
    universe_file = _resolve_path(
        root, str(global_config.get("universe", {}).get("file", "swing/data/universe.csv"))
    )
    profile_file = _resolve_path(
        root,
        str(global_config.get("sector_profiles", {}).get(
            "file", "swing/sector_profiles.yaml"
        )),
    )
    positions_file = _resolve_path(
        root, str(global_config.get("positions", {}).get(
            "file", "swing/positions.csv"
        )),
    )

    output_config = global_config.get("output", {}) or {}
    latest_signals_path = _resolve_path(
        root, str(output_config.get(
            "latest_signals_csv", "swing/output/latest_signals.csv"
        )),
    )
    history_path = _resolve_path(
        root, str(output_config.get(
            "signal_history_csv", "swing/output/signal_history.csv"
        )),
    )
    exit_events_path = _resolve_path(
        root, str(output_config.get(
            "latest_exit_events_csv", "swing/output/latest_exit_events.csv"
        )),
    )
    data_quality_path = _resolve_path(
        root, str(output_config.get(
            "data_quality_csv", "swing/output/data_quality.csv"
        )),
    )
    log_path = _resolve_path(
        root, str(output_config.get("scan_log_file", "swing/output/scan.log"))
    )

    logger = _configure_logger(log_path, global_config.get("logging", {}).get("level", "INFO"))
    logger.info("Starting independent swing scan.")
    logger.info("Project root: %s", root)

    expected_count = global_config.get("universe", {}).get("expected_unique_symbols", 150)
    universe = load_universe(universe_file, expected_count=expected_count)
    sector_profiles = load_sector_profiles(profile_file)
    profile_validation = validate_sector_profiles(universe, sector_profiles)

    if profile_validation["unknown_sectors_using_defaults"]:
        logger.warning(
            "Unknown sectors will use defaults: %s",
            ", ".join(profile_validation["unknown_sectors_using_defaults"]),
        )

    positions = _load_positions(positions_file)
    position_symbols = positions["symbol"].astype(str).str.upper().tolist()
    universe_symbols = universe["symbol"].astype(str).str.upper().tolist()
    symbols_to_download = list(dict.fromkeys(universe_symbols + position_symbols))

    data_config = global_config.get("data", {}) or {}
    market_config = global_config.get("market", {}) or {}
    timezone_name = str(
        global_config.get("app", {}).get(
            "timezone", market_config.get("timezone", "Asia/Kolkata")
        )
    )
    local_now = now or datetime.now(ZoneInfo(timezone_name))
    local_today = local_now.date().isoformat()

    download_errors: Dict[str, str] = {}
    if market_data_override is None:
        downloaded_data, download_errors = download_market_data(
            symbols_to_download,
            data_config,
            logger,
        )
    else:
        downloaded_data = {
            str(symbol).upper(): frame.copy()
            for symbol, frame in market_data_override.items()
        }

    min_bars = int(data_config.get("minimum_history_bars", 220))
    reject_stale = bool(data_config.get("reject_stale_data", True))
    holiday_file = _resolve_path(
        root, str(data_config.get(
            "holiday_calendar_file", "swing/data/nse_trading_holidays.csv"
        ))
    )
    holidays, calendar_configured, calendar_message = load_holidays(holiday_file)
    if not calendar_configured:
        logger.error("NSE session calendar is not configured: %s", calendar_message)
    else:
        logger.info("%s | holiday_dates=%d", calendar_message, len(holidays))

    indicators_by_symbol: Dict[str, pd.DataFrame] = {}
    data_issues = dict(download_errors)
    data_quality_rows: List[Dict[str, Any]] = []

    for symbol in symbols_to_download:
        raw = downloaded_data.get(symbol)
        if raw is None:
            raw = downloaded_data.get(str(symbol))
        if raw is None or raw.empty:
            reason = data_issues.get(symbol, "No price history returned")
            data_issues[symbol] = reason
            data_quality_rows.append({
                "symbol": symbol, "source": str(data_config.get("provider", "yfinance")),
                "latest_bar_date": None, "expected_session_date": None,
                "fetch_timestamp": local_now.isoformat(),
                "adjustment_basis": "auto_adjusted" if data_config.get("auto_adjust", True) else "unadjusted",
                "validation_status": "DOWNLOAD_ERROR", "validation_reason": reason,
            })
            continue

        normalized = normalize_ohlcv_frame(raw)
        validation = validate_daily_frame(
            symbol, normalized, now=local_now, minimum_history_bars=min_bars,
            holidays=holidays, holiday_calendar_configured=calendar_configured,
            require_holiday_calendar=bool(data_config.get("require_holiday_calendar", True)),
            source=str(data_config.get("provider", "yfinance")),
            adjustment_basis="auto_adjusted" if data_config.get("auto_adjust", True) else "unadjusted",
            require_latest_session=reject_stale,
            publication_delay_minutes=int(data_config.get("publication_delay_minutes", 30)),
        )
        data_quality_rows.append(validation.as_dict())
        if validation.validation_status != "VALID":
            data_issues[symbol] = f"{validation.validation_status}: {validation.validation_reason}"
            logger.warning("%s skipped: %s", symbol, data_issues[symbol])
            continue

        try:
            indicator_settings = global_config.get("indicators", {}) or {}
            enriched = add_indicators(
                normalized,
                sma_periods=indicator_settings.get("sma_periods", [20, 50, 200]),
                ema_periods=indicator_settings.get("ema_periods", [20]),
                rsi_period=int(indicator_settings.get("rsi_period", 14)),
                atr_period=int(indicator_settings.get("atr_period", 14)),
                volume_average_period=int(indicator_settings.get("volume_average_period", 20)),
                breakout_high_lookback=int(indicator_settings.get("breakout_high_lookback", 20)),
            )
            if enriched.empty:
                raise DataQualityError("Indicator calculation returned no rows")
            indicators_by_symbol[symbol] = enriched
        except Exception as exc:
            reason = f"Indicator error: {type(exc).__name__}: {exc}"
            data_issues[symbol] = reason
            logger.warning("%s skipped: %s", symbol, reason)
            data_quality_rows[-1]["validation_status"] = "INDICATOR_ERROR"
            data_quality_rows[-1]["validation_reason"] = reason

    data_quality_columns = [
        "symbol", "source", "latest_bar_date", "expected_session_date",
        "fetch_timestamp", "adjustment_basis", "validation_status", "validation_reason",
    ]
    _safe_write_csv(pd.DataFrame(data_quality_rows), data_quality_path, data_quality_columns)

    # Evaluate exits for recorded positions, including holdings outside the
    # configured entry universe when their symbol has downloadable history.
    exit_events: List[Dict[str, Any]] = []
    if not positions.empty:
        try:
            exit_events = evaluate_portfolio_exit_signals(
                indicators_by_symbol,
                positions,
                global_config,
            )
        except Exception as exc:
            logger.exception("Portfolio exit evaluation failed: %s", exc)

    # Build entry candidates only for configured universe symbols.
    history = _read_signal_history(history_path)
    raw_entry_signals: List[Dict[str, Any]] = []
    held_symbols = set(position_symbols)

    for _, stock_row in universe.iterrows():
        symbol = str(stock_row["symbol"]).upper()
        if symbol in held_symbols:
            continue
        indicator_frame = indicators_by_symbol.get(symbol)
        if indicator_frame is None:
            continue

        try:
            stock_bundle = build_stock_profile(
                universe, symbol, sector_profiles
            )
            candidates = evaluate_entry_signals(
                indicator_frame,
                stock_bundle["stock"],
                global_config,
                sector_profiles,
            )
            raw_entry_signals.extend(candidates)
        except Exception as exc:
            data_issues[symbol] = f"Signal evaluation error: {type(exc).__name__}: {exc}"
            logger.warning("%s signal evaluation failed: %s", symbol, exc)

    signal_config = global_config.get("signals", {}) or {}
    filtered_signals, cooldown_suppressed = _apply_signal_cooldown(
        raw_entry_signals,
        history,
        int(signal_config.get("minimum_signal_gap_days", 5)),
        bool(signal_config.get("do_not_repeat_same_signal_without_new_setup", True)),
    )

    # Apply risk sizing. Proposed quantities are indicative only. Temporary
    # reservations prevent multiple same-run signals from exceeding the
    # configured portfolio risk limits if the user acts on every alert.
    risk_config = global_config.get("risk", {}) or {}

    # Prefer the private GitHub Actions secret. Fall back to YAML only for
    # local development; never log or include the account-equity value in
    # reports, notifications, or exception messages.
    equity_env_name = str(
        risk_config.get("account_equity_env", "SWING_ACCOUNT_EQUITY_INR")
    )
    equity_env_value = os.getenv(equity_env_name, "").strip()
    if equity_env_value:
        try:
            account_equity = float(equity_env_value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{equity_env_name} must contain a positive numeric INR value."
            ) from None
        if not math.isfinite(account_equity) or account_equity <= 0:
            raise ValueError(
                f"{equity_env_name} must contain a positive numeric INR value."
            )
    else:
        account_equity = risk_config.get("account_equity_inr")
        if account_equity not in (None, ""):
            try:
                account_equity = float(account_equity)
            except (TypeError, ValueError):
                raise ValueError(
                    "risk.account_equity_inr must be a positive numeric INR value."
                ) from None
            if not math.isfinite(account_equity) or account_equity <= 0:
                raise ValueError(
                    "risk.account_equity_inr must be a positive numeric INR value."
                )

    existing_position_records = positions.to_dict(orient="records")
    risk_reservations: List[Dict[str, Any]] = list(existing_position_records)

    final_signals: List[Dict[str, Any]] = []
    for signal in filtered_signals:
        symbol = str(signal["symbol"]).upper()
        stock_match = universe.loc[
            universe["symbol"].astype(str).str.upper().eq(symbol)
        ]
        stock_sector = (
            str(stock_match.iloc[0]["sector"]) if not stock_match.empty else ""
        )
        effective_profile = (
            build_stock_profile(universe, symbol, sector_profiles)["sector_profile"]
            if not stock_match.empty else {}
        )

        if account_equity in (None, ""):
            signal["risk_status"] = "NOT_CONFIGURED"
            signal["risk_reason"] = (
                "Set the SWING_ACCOUNT_EQUITY_INR GitHub Secret (or configure "
                "risk.account_equity_inr locally) to calculate quantity and "
                "check portfolio risk."
            )
            signal["proposed_quantity"] = None
            signal["proposed_position_value_inr"] = None
            signal["proposed_trade_risk_inr"] = None
            signal["projected_total_initial_risk_inr"] = None
        else:
            try:
                risk_result = calculate_position_size(
                    symbol=symbol,
                    entry_price=signal["entry_reference_price"],
                    initial_stop=signal["initial_stop"],
                    swing_config=global_config,
                    account_equity_inr=account_equity,
                    existing_positions=risk_reservations,
                    sector_profile=effective_profile,
                )
                signal["risk_status"] = (
                    "APPROVED" if risk_result.get("approved") else "REJECTED"
                )
                signal["risk_reason"] = risk_result.get("reason", "")
                signal["proposed_quantity"] = risk_result.get("proposed_quantity")
                signal["proposed_position_value_inr"] = risk_result.get(
                    "proposed_position_value_inr"
                )
                signal["proposed_trade_risk_inr"] = risk_result.get(
                    "proposed_trade_risk_inr"
                )
                signal["projected_total_initial_risk_inr"] = risk_result.get(
                    "projected_total_initial_risk_inr"
                )

                if risk_result.get("approved"):
                    risk_reservations.append({
                        "symbol": symbol,
                        "entry_price": signal["entry_reference_price"],
                        "initial_stop": signal["initial_stop"],
                        "quantity": risk_result["proposed_quantity"],
                        "entry_date": signal["signal_date"],
                    })
            except Exception as exc:
                signal["risk_status"] = "RISK_CHECK_ERROR"
                signal["risk_reason"] = f"{type(exc).__name__}: {exc}"
                signal["proposed_quantity"] = None
                signal["proposed_position_value_inr"] = None
                signal["proposed_trade_risk_inr"] = None
                signal["projected_total_initial_risk_inr"] = None

        final_signals.append(signal)

    # Persist latest candidates, candidate history, and exit-review events.
    signals_frame = pd.DataFrame(final_signals)
    _safe_write_csv(signals_frame, latest_signals_path, SIGNAL_COLUMNS)
    _append_signal_history(final_signals, history_path)

    exits_frame = pd.DataFrame(exit_events)
    _safe_write_csv(exits_frame, exit_events_path, EXIT_COLUMNS)

    risk_approved_count = sum(item.get("risk_status") == "APPROVED" for item in final_signals)
    risk_rejected_count = sum(item.get("risk_status") == "REJECTED" for item in final_signals)
    risk_unconfigured_count = sum(
        item.get("risk_status") == "NOT_CONFIGURED" for item in final_signals
    )

    summary = {
        "scan_date": local_today,
        "universe_count": len(universe),
        "usable_data_count": len(indicators_by_symbol),
        "entry_candidate_count": len(final_signals),
        "risk_approved_count": risk_approved_count,
        "risk_rejected_count": risk_rejected_count,
        "risk_unconfigured_count": risk_unconfigured_count,
        "exit_event_count": len(exit_events),
        "data_issue_count": len(data_issues),
        "cooldown_suppressed_count": cooldown_suppressed,
        "sector_profile_validation": profile_validation,
        "output_files": {
            "latest_signals": str(latest_signals_path),
            "signal_history": str(history_path),
            "latest_exit_events": str(exit_events_path),
            "data_quality": str(data_quality_path),
            "scan_log": str(log_path),
        },
    }

    logger.info(
        "Scan finished | universe=%d | usable=%d | entry_candidates=%d | "
        "risk_approved=%d | risk_rejected=%d | risk_unconfigured=%d | "
        "exit_events=%d | data_issues=%d | cooldown_suppressed=%d",
        summary["universe_count"],
        summary["usable_data_count"],
        summary["entry_candidate_count"],
        summary["risk_approved_count"],
        summary["risk_rejected_count"],
        summary["risk_unconfigured_count"],
        summary["exit_event_count"],
        summary["data_issue_count"],
        summary["cooldown_suppressed_count"],
    )

    if data_issues:
        logger.warning("Data issues (first 20): %s", dict(list(data_issues.items())[:20]))

    if send_telegram:
        notification_messages = _build_telegram_messages(
            final_signals,
            exit_events,
            summary,
            global_config.get("notifications", {}) or {},
            local_today,
        )
        sent, failed = _send_telegram(
            notification_messages,
            global_config.get("notifications", {}) or {},
            logger,
        )
        summary["telegram_messages_sent"] = sent
        summary["telegram_messages_failed"] = failed

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the independent NSE swing-trading signal scanner."
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Repository root containing the swing/ folder (defaults to auto-detected root).",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Run the scan and write CSV reports without Telegram notifications.",
    )
    args = parser.parse_args()

    try:
        result = run_scan(
            project_root=args.root,
            send_telegram=not args.no_telegram,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0
    except Exception as exc:
        logging.exception("Swing scan failed: %s", exc)
        print(f"Swing scan failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
