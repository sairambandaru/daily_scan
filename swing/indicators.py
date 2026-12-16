"""
Technical indicators for the independent swing-trading scanner.

Input:
    A pandas DataFrame with Open, High, Low, Close, Volume columns.
    A single-symbol yfinance download is supported, including its common
    MultiIndex column layout.

Output:
    A copy of the input data with SMA, EMA, RSI, ATR, volume, turnover,
    and prior-period breakout reference columns.

Important:
    Rolling volume, turnover, and breakout-high baselines are shifted by one
    session. This prevents the current candle from being included in its own
    confirmation baseline (look-ahead / self-inclusion bias).
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd


OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def _normalise_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Return standard OHLCV column names from flat or yfinance MultiIndex data."""
    frame = data.copy()

    if isinstance(frame.columns, pd.MultiIndex):
        normalised = []
        for column in frame.columns:
            parts = [str(part).strip() for part in column]
            matches = [
                part for part in parts
                if part.lower() in {name.lower() for name in OHLCV_COLUMNS}
            ]
            if len(matches) != 1:
                normalised.append(None)
            else:
                canonical = next(
                    name for name in OHLCV_COLUMNS
                    if name.lower() == matches[0].lower()
                )
                normalised.append(canonical)

        keep_positions = [i for i, name in enumerate(normalised) if name is not None]
        frame = frame.iloc[:, keep_positions].copy()
        frame.columns = [normalised[i] for i in keep_positions]
    else:
        rename_map = {}
        for column in frame.columns:
            text = str(column).strip()
            for expected in OHLCV_COLUMNS:
                if text.lower() == expected.lower():
                    rename_map[column] = expected
                    break
        frame = frame.rename(columns=rename_map)

    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(
            "Input contains more than one series of OHLCV columns. "
            "Pass data for one ticker at a time. "
            f"Duplicate columns: {duplicated}"
        )

    missing = [name for name in OHLCV_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(
            "Input data is missing required OHLCV columns: "
            + ", ".join(missing)
        )

    return frame


def _prepare_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare a single-symbol OHLCV DataFrame."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if data.empty:
        raise ValueError("Cannot calculate indicators from an empty DataFrame")

    frame = _normalise_columns(data)

    # Convert values to numbers and discard incomplete OHLCV rows.
    for column in OHLCV_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=list(OHLCV_COLUMNS)).copy()
    if frame.empty:
        raise ValueError("No complete numeric OHLCV rows were found")

    frame = frame.sort_index()

    if frame.index.has_duplicates:
        raise ValueError(
            "Input index contains duplicate timestamps/dates. "
            "Deduplicate the source data before calculating indicators."
        )

    if (frame[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be greater than zero")

    if (frame["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")

    invalid_range = frame["High"] < frame["Low"]
    if invalid_range.any():
        raise ValueError("Found rows where High is lower than Low")

    return frame


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate RSI using Wilder's exponential smoothing.

    RSI is undefined until a full initial period is available. A completely
    flat series is assigned RSI 50 once the warm-up period is complete.
    """
    if period < 2:
        raise ValueError("RSI period must be at least 2")

    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    average_gain = gain.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    average_loss = loss.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()

    relative_strength = average_gain / average_loss
    rsi = 100 - (100 / (1 + relative_strength))

    # Handle zero-loss, zero-gain, and perfectly flat periods explicitly.
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_gain == 0) & (average_loss > 0), 0)
    rsi = rsi.mask((average_gain == 0) & (average_loss == 0), 50)

    return rsi.clip(lower=0, upper=100).rename(f"rsi_{period}")


def calculate_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calculate Average True Range using Wilder's smoothing."""
    if period < 1:
        raise ValueError("ATR period must be at least 1")

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()

    return atr.rename(f"atr_{period}")


def add_indicators(
    data: pd.DataFrame,
    sma_periods: Iterable[int] = (20, 50, 200),
    ema_periods: Iterable[int] = (20,),
    rsi_period: int = 14,
    atr_period: int = 14,
    volume_average_period: int = 20,
    breakout_high_lookback: int = 20,
) -> pd.DataFrame:
    """
    Add the indicators used by the swing scanner.

    Added columns (with default settings):
        sma_20, sma_50, sma_200
        ema_20
        rsi_14
        atr_14, atr_pct
        avg_volume_20, volume_ratio
        avg_turnover_20_inr
        prior_20d_high

    `avg_volume_20`, `avg_turnover_20_inr`, and `prior_20d_high` use only
    sessions before the current row. `volume_ratio` compares current volume
    with that previous-session average.
    """
    if volume_average_period < 1:
        raise ValueError("volume_average_period must be at least 1")
    if breakout_high_lookback < 1:
        raise ValueError("breakout_high_lookback must be at least 1")

    frame = _prepare_ohlcv(data)

    for period in sma_periods:
        if period < 1:
            raise ValueError("SMA periods must be positive integers")
        frame[f"sma_{period}"] = frame["Close"].rolling(
            window=period, min_periods=period
        ).mean()

    for period in ema_periods:
        if period < 1:
            raise ValueError("EMA periods must be positive integers")
        frame[f"ema_{period}"] = frame["Close"].ewm(
            span=period, adjust=False, min_periods=period
        ).mean()

    frame[f"rsi_{rsi_period}"] = calculate_rsi(
        frame["Close"], period=rsi_period
    )
    frame[f"atr_{atr_period}"] = calculate_atr(
        frame["High"],
        frame["Low"],
        frame["Close"],
        period=atr_period,
    )

    atr_column = f"atr_{atr_period}"
    frame["atr_pct"] = (frame[atr_column] / frame["Close"]) * 100

    # Shift first: current volume is compared with the prior N sessions.
    frame[f"avg_volume_{volume_average_period}"] = (
        frame["Volume"]
        .rolling(window=volume_average_period, min_periods=volume_average_period)
        .mean()
        .shift(1)
    )

    average_volume_column = f"avg_volume_{volume_average_period}"
    frame["volume_ratio"] = (
        frame["Volume"] / frame[average_volume_column].replace(0, pd.NA)
    )

    daily_turnover = frame["Close"] * frame["Volume"]
    frame[f"avg_turnover_{volume_average_period}_inr"] = (
        daily_turnover
        .rolling(window=volume_average_period, min_periods=volume_average_period)
        .mean()
        .shift(1)
    )

    # Exclude the current session's High from its own breakout threshold.
    frame[f"prior_{breakout_high_lookback}d_high"] = (
        frame["High"]
        .rolling(
            window=breakout_high_lookback,
            min_periods=breakout_high_lookback,
        )
        .max()
        .shift(1)
    )

    return frame
