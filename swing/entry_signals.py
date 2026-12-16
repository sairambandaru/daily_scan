"""
Entry-signal evaluation for the independent swing-trading scanner.

This module does not download market data and does not place broker orders.
It expects one symbol's OHLCV data to have already been enriched by
swing/indicators.py.

Public entry point:
    evaluate_entry_signals(indicator_data, stock, swing_config,
                           sector_profiles_config)

Expected `stock` keys:
    symbol, company_name, sector, market_cap_category

Expected sector profile YAML structure:
    defaults: {...}
    sector_profiles: {<sector name>: {...}}

The returned list may contain zero, one, or two candidate signals.
All conditions are evaluated using the latest row supplied by the caller.
The caller is responsible for passing only completed daily candles.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    result: Dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def get_effective_sector_profile(
    sector: Optional[str],
    sector_profiles_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return shared defaults overlaid with the matching sector profile."""
    defaults = sector_profiles_config.get("defaults", {}) or {}
    profiles = sector_profiles_config.get("sector_profiles", {}) or {}
    sector_override = profiles.get(sector, {}) if sector else {}
    return _deep_merge(defaults, sector_override or {})


def _as_float(row: pd.Series, column: str) -> Optional[float]:
    """Safely return a finite numeric value from the latest indicator row."""
    if column not in row.index:
        return None
    value = pd.to_numeric(row[column], errors="coerce")
    if pd.isna(value):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _date_string(value: Any) -> str:
    """Convert a pandas-like date index value into an ISO date string."""
    try:
        return pd.Timestamp(value).date().isoformat()
    except Exception:
        return str(value)


def _within(value: float, lower: float, upper: float) -> bool:
    return lower <= value <= upper


def _build_signal(
    *,
    symbol: str,
    company_name: str,
    sector: str,
    market_cap_category: str,
    strategy: str,
    signal_date: str,
    close: float,
    atr: float,
    atr_pct: float,
    rsi: float,
    volume_ratio: Optional[float],
    avg_turnover: Optional[float],
    reference_price: Optional[float],
    risk_profile: Mapping[str, Any],
    reason: str,
) -> Optional[Dict[str, Any]]:
    """Create a long-only candidate with an ATR-based initial stop."""
    atr_multiple = float(risk_profile.get("atr_stop_multiple", 2.0))
    max_stop_pct = float(risk_profile.get("max_initial_stop_pct", 10.0))

    if atr <= 0 or close <= 0 or atr_multiple <= 0:
        return None

    stop_loss = close - (atr * atr_multiple)
    stop_distance_pct = ((close - stop_loss) / close) * 100

    if stop_loss <= 0 or stop_distance_pct > max_stop_pct:
        return None

    return {
        "symbol": symbol,
        "company_name": company_name,
        "sector": sector,
        "market_cap_category": market_cap_category,
        "strategy": strategy,
        "signal_date": signal_date,
        "close": round(close, 2),
        "entry_reference_price": round(close, 2),
        "initial_stop": round(stop_loss, 2),
        "stop_distance_pct": round(stop_distance_pct, 2),
        "atr": round(atr, 2),
        "atr_pct": round(atr_pct, 2),
        "rsi": round(rsi, 2),
        "volume_ratio": round(volume_ratio, 2) if volume_ratio is not None else None,
        "avg_turnover_20_inr": (
            round(avg_turnover, 2) if avg_turnover is not None else None
        ),
        "reference_price": (
            round(reference_price, 2) if reference_price is not None else None
        ),
        "reason": reason,
    }


def evaluate_entry_signals(
    indicator_data: pd.DataFrame,
    stock: Mapping[str, Any],
    swing_config: Mapping[str, Any],
    sector_profiles_config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Evaluate enabled breakout and pullback setups for one stock.

    The function returns candidate signals only. A missing indicator, missing
    liquidity value, or failed required condition prevents that setup from
    producing a signal. No missing value is silently treated as zero.

    `indicator_data` should be sorted or sortable by date and contain the
    columns emitted by `swing/indicators.py`.
    """
    if not isinstance(indicator_data, pd.DataFrame) or indicator_data.empty:
        return []

    data = indicator_data.sort_index()
    row = data.iloc[-1]
    previous = data.iloc[-2] if len(data) >= 2 else None

    symbol = str(stock.get("symbol", "")).strip()
    company_name = str(stock.get("company_name", "")).strip()
    sector = str(stock.get("sector", "")).strip()
    market_cap_category = str(stock.get("market_cap_category", "")).strip()

    if not symbol:
        raise ValueError("stock['symbol'] is required")

    global_indicators = swing_config.get("indicators", {}) or {}
    strategies = swing_config.get("strategies", {}) or {}

    volume_period = int(global_indicators.get("volume_average_period", 20))
    breakout_lookback = int(global_indicators.get("breakout_high_lookback", 20))
    rsi_period = int(global_indicators.get("rsi_period", 14))
    atr_period = int(global_indicators.get("atr_period", 14))
    ema_periods = global_indicators.get("ema_periods", [20])
    ema_period = int(ema_periods[0]) if ema_periods else 20

    profile = get_effective_sector_profile(sector, sector_profiles_config)
    liquidity_cfg = profile.get("liquidity", {}) or {}
    min_turnover_by_cap = liquidity_cfg.get("min_avg_daily_turnover_inr", {}) or {}
    min_turnover = min_turnover_by_cap.get(market_cap_category)

    breakout_cfg = strategies.get("breakout", {}) or {}
    pullback_cfg = strategies.get("pullback", {}) or {}
    risk_cfg = profile.get("risk", {}) or {}
    volatility_cfg = profile.get("volatility", {}) or {}

    close = _as_float(row, "Close")
    open_price = _as_float(row, "Open")
    atr = _as_float(row, f"atr_{atr_period}")
    atr_pct = _as_float(row, "atr_pct")
    rsi = _as_float(row, f"rsi_{rsi_period}")
    avg_turnover = _as_float(row, f"avg_turnover_{volume_period}_inr")
    volume_ratio = _as_float(row, "volume_ratio")

    if any(value is None for value in (close, open_price, atr, atr_pct, rsi)):
        return []

    # Apply common volatility and liquidity gates to both setup types.
    max_atr_pct = volatility_cfg.get("max_atr_pct")
    if max_atr_pct is not None and atr_pct > float(max_atr_pct):
        return []

    if min_turnover is not None:
        if avg_turnover is None or avg_turnover < float(min_turnover):
            return []

    signal_date = _date_string(data.index[-1])
    signals: List[Dict[str, Any]] = []

    # ----------------------------- Breakout -----------------------------
    if breakout_cfg.get("enabled", True):
        trend_cfg = breakout_cfg.get("trend", {}) or {}
        trigger_cfg = breakout_cfg.get("trigger", {}) or {}

        sma50 = _as_float(row, "sma_50")
        sma200 = _as_float(row, "sma_200")
        prior_high = _as_float(row, f"prior_{breakout_lookback}d_high")
        ema20 = _as_float(row, f"ema_{ema_period}")

        trend_ok = (
            close > sma50
            and close > sma200
            and sma50 > sma200
        ) if None not in (sma50, sma200) else False

        if not trend_cfg.get("require_close_above_sma50", True):
            trend_ok = True if sma200 is not None and sma50 is not None and sma50 > sma200 else trend_ok
        if not trend_cfg.get("require_close_above_sma200", True):
            if sma50 is not None and sma200 is not None and close > sma50 and sma50 > sma200:
                trend_ok = True
        if not trend_cfg.get("require_sma50_above_sma200", True):
            if sma50 is not None and sma200 is not None:
                trend_ok = close > sma50 and close > sma200

        prior_high_ok = (
            prior_high is not None and close > prior_high
            if trigger_cfg.get("compare_with_prior_completed_high", True)
            else True
        )

        volume_ok = True
        if trigger_cfg.get("volume_confirmation", True):
            breakout_profile = profile.get("breakout", {}) or {}
            required_volume = float(breakout_profile.get("volume_multiple", 1.5))
            volume_ok = volume_ratio is not None and volume_ratio >= required_volume

        breakout_profile = profile.get("breakout", {}) or {}
        rsi_ok = True
        if trigger_cfg.get("use_sector_profile_rsi_range", True):
            rsi_ok = _within(
                rsi,
                float(breakout_profile.get("rsi_min", 55)),
                float(breakout_profile.get("rsi_max", 72)),
            )

        extension_ok = True
        extension_pct = None
        if trigger_cfg.get("use_sector_profile_max_extension", True):
            max_extension = float(
                breakout_profile.get("max_extension_from_ema20_pct", 8.0)
            )
            if ema20 is None or ema20 <= 0:
                extension_ok = False
            else:
                extension_pct = ((close / ema20) - 1) * 100
                extension_ok = extension_pct <= max_extension

        if (
            trend_ok
            and prior_high_ok
            and volume_ok
            and rsi_ok
            and extension_ok
        ):
            signal = _build_signal(
                symbol=symbol,
                company_name=company_name,
                sector=sector,
                market_cap_category=market_cap_category,
                strategy="BREAKOUT",
                signal_date=signal_date,
                close=close,
                atr=atr,
                atr_pct=atr_pct,
                rsi=rsi,
                volume_ratio=volume_ratio,
                avg_turnover=avg_turnover,
                reference_price=prior_high,
                risk_profile=risk_cfg,
                reason=(
                    f"Close above prior {breakout_lookback}-session high; "
                    "trend, volume, RSI, extension and risk filters passed."
                ),
            )
            if signal is not None:
                signal["extension_from_ema20_pct"] = (
                    round(extension_pct, 2) if extension_pct is not None else None
                )
                signals.append(signal)

    # ------------------------------ Pullback -----------------------------
    if pullback_cfg.get("enabled", True) and previous is not None:
        trend_cfg = pullback_cfg.get("trend", {}) or {}
        setup_cfg = pullback_cfg.get("setup", {}) or {}

        sma50 = _as_float(row, "sma_50")
        sma200 = _as_float(row, "sma_200")
        ema20 = _as_float(row, f"ema_{ema_period}")

        trend_ok = (
            sma200 is not None
            and sma50 is not None
            and close > sma200
            and sma50 > sma200
        )

        if not trend_cfg.get("require_close_above_sma200", True):
            trend_ok = sma50 is not None and sma200 is not None and sma50 > sma200
        if not trend_cfg.get("require_sma50_above_sma200", True):
            trend_ok = sma200 is not None and close > sma200

        pullback_profile = profile.get("pullback", {}) or {}
        max_distance_atr = float(
            pullback_profile.get("max_distance_from_ema20_atr", 0.75)
        )

        ema_distance_ok = False
        reference_support = None
        if ema20 is not None and atr > 0:
            ema_distance = abs(close - ema20)
            ema_distance_ok = ema_distance <= max_distance_atr * atr
            reference_support = ema20

        if setup_cfg.get("allow_sma50_support", True) and sma50 is not None and atr > 0:
            sma50_distance_ok = abs(close - sma50) <= max_distance_atr * atr
            if sma50_distance_ok and (
                not ema_distance_ok
                or abs(close - sma50) < abs(close - ema20)
            ):
                ema_distance_ok = True
                reference_support = sma50

        bullish_candle = close > open_price

        reclaim_required = bool(
            pullback_profile.get("require_reclaim_of_ema20", True)
        )
        reclaim_ok = ema20 is not None and close > ema20
        if reclaim_required:
            previous_close = _as_float(previous, "Close")
            previous_ema20 = _as_float(previous, f"ema_{ema_period}")
            reclaim_ok = (
                previous_close is not None
                and previous_ema20 is not None
                and previous_close <= previous_ema20
                and close > ema20
            )

        rsi_ok = _within(
            rsi,
            float(pullback_profile.get("rsi_min", 45)),
            float(pullback_profile.get("rsi_max", 65)),
        )

        if trend_ok and ema_distance_ok and bullish_candle and reclaim_ok and rsi_ok:
            signal = _build_signal(
                symbol=symbol,
                company_name=company_name,
                sector=sector,
                market_cap_category=market_cap_category,
                strategy="PULLBACK",
                signal_date=signal_date,
                close=close,
                atr=atr,
                atr_pct=atr_pct,
                rsi=rsi,
                volume_ratio=volume_ratio,
                avg_turnover=avg_turnover,
                reference_price=reference_support,
                risk_profile=risk_cfg,
                reason=(
                    "Uptrend intact; price recovered above EMA20 after a pullback, "
                    "with bullish candle, RSI, proximity and risk filters passed."
                ),
            )
            if signal is not None:
                signals.append(signal)

    return signals
