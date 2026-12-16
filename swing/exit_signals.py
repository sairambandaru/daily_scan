"""
Exit-condition monitoring for the independent swing-trading scanner.

This module evaluates existing positions and emits review alerts only.
It does NOT place orders, modify broker holdings, or decide execution.

Public entry point:
    evaluate_exit_signals(indicator_data, position, swing_config)

Expected `position` keys:
    symbol, entry_price, quantity, entry_date, initial_stop

Expected indicator columns (from swing/indicators.py):
    Open, High, Low, Close, ema_20, sma_50

The caller should pass only completed daily candles for the position's symbol.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd


def _number(value: Any) -> Optional[float]:
    """Convert a value to a finite float; return None for invalid values."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if pd.isna(result) or result in (float("inf"), float("-inf")):
        return None

    return result


def _date_only(value: Any) -> Optional[pd.Timestamp]:
    """Parse a date-like value and normalise it to midnight."""
    try:
        return pd.Timestamp(value).normalize()
    except (TypeError, ValueError, OverflowError):
        return None


def evaluate_exit_signals(
    indicator_data: pd.DataFrame,
    position: Mapping[str, Any],
    swing_config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Evaluate one long position and return zero or more exit-review events.

    Event rules:
      1. STOP_LOSS_BREACH:
         Latest daily Low is at or below initial_stop.
      2. TARGET_REACHED_REVIEW:
         Latest daily High reaches entry_price + R * initial risk.
         R is configured by exits.target_r_multiple_for_first_review.
      3. EMA20_TREND_REVIEW:
         Latest Close is below EMA20 when that review rule is enabled.
      4. TWO_CLOSES_BELOW_SMA50:
         Latest two completed closes are each below their respective SMA50.

    Important daily-candle limitation:
      If the same daily candle touches both the initial stop and target, the
      OHLC data cannot reveal which level was touched first. The function
      emits BOTH events and marks the day as ambiguous; it does not assume
      an execution sequence.

    Trailing rules are review conditions only. This module does not calculate
    or persist a new trailing-stop price.
    """
    if not isinstance(indicator_data, pd.DataFrame) or indicator_data.empty:
        return []

    required_columns = {"Open", "High", "Low", "Close"}
    missing = sorted(required_columns.difference(indicator_data.columns))
    if missing:
        raise ValueError(
            "indicator_data is missing required columns: " + ", ".join(missing)
        )

    symbol = str(position.get("symbol", "")).strip()
    if not symbol:
        raise ValueError("position['symbol'] is required")

    entry_price = _number(position.get("entry_price"))
    quantity = _number(position.get("quantity"))
    initial_stop = _number(position.get("initial_stop"))
    entry_date = _date_only(position.get("entry_date"))

    if entry_price is None or entry_price <= 0:
        raise ValueError(f"{symbol}: entry_price must be a positive number")
    if quantity is None or quantity <= 0:
        raise ValueError(f"{symbol}: quantity must be a positive number")
    if initial_stop is None or initial_stop <= 0:
        raise ValueError(f"{symbol}: initial_stop must be a positive number")
    if initial_stop >= entry_price:
        raise ValueError(
            f"{symbol}: initial_stop must be below entry_price for a long position"
        )
    if entry_date is None:
        raise ValueError(f"{symbol}: entry_date must be a valid date")

    data = indicator_data.sort_index().copy()
    data.index = pd.to_datetime(data.index)

    latest_date = _date_only(data.index[-1])
    if latest_date is None or latest_date <= entry_date:
        # Do not raise an exit event on the entry date or on earlier data.
        return []

    latest = data.iloc[-1]
    close = _number(latest.get("Close"))
    low = _number(latest.get("Low"))
    high = _number(latest.get("High"))

    if close is None or low is None or high is None:
        return []

    if low > high:
        raise ValueError(f"{symbol}: latest candle has Low greater than High")

    exits_cfg = swing_config.get("exits", {}) or {}
    target_r = _number(exits_cfg.get("target_r_multiple_for_first_review"))
    if target_r is None or target_r <= 0:
        target_r = 2.0

    initial_risk_per_share = entry_price - initial_stop
    target_price = entry_price + (initial_risk_per_share * target_r)

    stop_touched = (
        bool(exits_cfg.get("atr_stop_enabled", True))
        and low <= initial_stop
    )
    target_touched = high >= target_price

    stop_and_target_same_day = stop_touched and target_touched

    events: List[Dict[str, Any]] = []
    common = {
        "symbol": symbol,
        "signal_date": latest_date.date().isoformat(),
        "entry_price": round(entry_price, 2),
        "quantity": int(quantity) if quantity.is_integer() else quantity,
        "initial_stop": round(initial_stop, 2),
        "last_close": round(close, 2),
        "target_price": round(target_price, 2),
        "target_r_multiple": round(target_r, 2),
        "initial_risk_per_share": round(initial_risk_per_share, 2),
        "execution": "REVIEW_ONLY_NO_ORDER_PLACED",
        "same_day_stop_target_ambiguity": stop_and_target_same_day,
    }

    if stop_touched:
        events.append({
            **common,
            "event": "STOP_LOSS_BREACH",
            "priority": "CRITICAL",
            "reference_price": round(initial_stop, 2),
            "reason": (
                "Daily Low touched or crossed the recorded initial stop. "
                "Review the actual price path and broker/order status."
            ),
        })

    if target_touched:
        events.append({
            **common,
            "event": "TARGET_REACHED_REVIEW",
            "priority": "INFO",
            "reference_price": round(target_price, 2),
            "reason": (
                f"Daily High reached the configured {target_r:g}R review level. "
                "Review partial-profit and trailing-stop rules manually."
            ),
        })

    if exits_cfg.get("review_trailing_stop_on_ema20_close_below", True):
        ema20 = _number(latest.get("ema_20"))
        if ema20 is not None and close < ema20:
            events.append({
                **common,
                "event": "EMA20_TREND_REVIEW",
                "priority": "WARNING",
                "reference_price": round(ema20, 2),
                "reason": "Daily Close is below EMA20; review the position's trend.",
            })

    below_sma50_count = int(
        exits_cfg.get("review_exit_after_consecutive_closes_below_sma50", 2)
    )
    if below_sma50_count < 1:
        below_sma50_count = 2

    if len(data) >= below_sma50_count and "sma_50" in data.columns:
        recent = data.tail(below_sma50_count)
        recent_close = pd.to_numeric(recent["Close"], errors="coerce")
        recent_sma50 = pd.to_numeric(recent["sma_50"], errors="coerce")

        valid = recent_close.notna() & recent_sma50.notna()
        consecutive_below = (
            bool(valid.all())
            and bool((recent_close < recent_sma50).all())
        )

        if consecutive_below:
            events.append({
                **common,
                "event": "TWO_CLOSES_BELOW_SMA50",
                "priority": "WARNING",
                "reference_price": (
                    round(float(recent_sma50.iloc[-1]), 2)
                ),
                "reason": (
                    f"{below_sma50_count} consecutive completed daily closes "
                    "are below their SMA50 values; review the trend."
                ),
            })

    if stop_and_target_same_day:
        events.append({
            **common,
            "event": "STOP_TARGET_ORDER_AMBIGUOUS",
            "priority": "CRITICAL",
            "reference_price": None,
            "reason": (
                "The same daily candle touched both the stop and target. "
                "Daily OHLC data cannot establish which was reached first."
            ),
        })

    return events


def evaluate_portfolio_exit_signals(
    market_data_by_symbol: Mapping[str, pd.DataFrame],
    positions: pd.DataFrame,
    swing_config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Evaluate all rows in positions.csv.

    `market_data_by_symbol` maps symbols to their indicator DataFrames.
    Rows with missing market data are skipped; malformed position rows raise
    ValueError so data issues are not silently hidden.
    """
    required_position_columns = {
        "symbol", "entry_price", "quantity", "entry_date", "initial_stop"
    }
    missing = sorted(required_position_columns.difference(positions.columns))
    if missing:
        raise ValueError(
            "positions is missing required columns: " + ", ".join(missing)
        )

    all_events: List[Dict[str, Any]] = []

    for _, row in positions.iterrows():
        symbol = str(row["symbol"]).strip()
        if not symbol or symbol.lower() == "nan":
            continue

        indicator_data = market_data_by_symbol.get(symbol)
        if indicator_data is None or indicator_data.empty:
            continue

        position = {
            "symbol": symbol,
            "entry_price": row["entry_price"],
            "quantity": row["quantity"],
            "entry_date": row["entry_date"],
            "initial_stop": row["initial_stop"],
        }
        all_events.extend(
            evaluate_exit_signals(indicator_data, position, swing_config)
        )

    return all_events
