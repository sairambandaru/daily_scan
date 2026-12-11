
import argparse
import logging
import os
import sys
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
TELEGRAM_MAX_LEN = 4096

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("nse_eod_scanner")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NSE EOD & Weekly Watchlist Scanner"
    )
    parser.add_argument(
        "--weekly",
        action="store_true",
        help="Send weekly summary of tracked stocks and distance from 50-DMA and 200-DMA.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run even if today's IST ^NSEI candle is missing.",
    )
    return parser.parse_args()


def load_config(path: str = "config.yaml") -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    compounders = [
        str(t).strip().upper()
        for t in data.get("compounders", [])
        if str(t).strip()
    ]
    cyclicals_psu = [
        str(t).strip().upper()
        for t in data.get("cyclicals_psu", [])
        if str(t).strip()
    ]

    if not compounders and not cyclicals_psu:
        raise ValueError(
            "No tickers found in config.yaml under compounders or cyclicals_psu."
        )

    return {
        "compounders": compounders,
        "cyclicals_psu": cyclicals_psu,
    }


def extract_ticker_df(
    raw_data: pd.DataFrame, ticker: str
) -> Optional[pd.DataFrame]:

    if raw_data is None or raw_data.empty:
        return None

    df: Optional[pd.DataFrame] = None

    if isinstance(raw_data.columns, pd.MultiIndex):
        lvl0 = raw_data.columns.get_level_values(0)
        lvl1 = raw_data.columns.get_level_values(1)

        if ticker in lvl1:
            df = raw_data.xs(ticker, level=1, axis=1).copy()
        elif ticker in lvl0:
            df = raw_data.xs(ticker, level=0, axis=1).copy()
        else:
            return None
    else:
        df = raw_data.copy()

    df.columns = [
        c[0] if isinstance(c, tuple) else str(c)
        for c in df.columns
    ]

    required_cols = ["Open", "High", "Low", "Close"]

    if not all(col in df.columns for col in required_cols):
        return None

    df = df[
        required_cols + (["Volume"] if "Volume" in df.columns else [])
    ].copy()

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Open", "Low", "Close"])

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    return df.sort_index()


def download_batch_data(
    tickers: List[str]
) -> Dict[str, pd.DataFrame]:

    unique_tickers = list(dict.fromkeys(tickers))
    results: Dict[str, pd.DataFrame] = {}

    if not unique_tickers:
        return results

    try:
        bulk = yf.download(
            tickers=unique_tickers,
            period="2y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        logger.warning(
            "Bulk download failed (%s); falling back to per-ticker download.",
            exc,
        )
        bulk = pd.DataFrame()

    for ticker in unique_tickers:
        df = (
            extract_ticker_df(bulk, ticker)
            if bulk is not None and not bulk.empty
            else None
        )

        if df is None or df.empty:
            try:
                single = yf.download(
                    tickers=ticker,
                    period="2y",
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                )
                df = extract_ticker_df(single, ticker)
            except Exception as exc:
                logger.error("Failed to download %s: %s", ticker, exc)
                continue

        if df is None or len(df) < 206:
            logger.warning(
                "Skipping %s: insufficient history (%d rows; need >=206).",
                ticker,
                0 if df is None else len(df),
            )
            continue

        results[ticker] = df

    return results


def check_market_candle_ist() -> Tuple[bool, str, str]:

    now_ist = datetime.now(IST)
    today_ist_date = now_ist.date()
    display_date = now_ist.strftime("%d-%b-%Y")

    try:
        nifty_raw = yf.download(
            tickers="^NSEI",
            period="10d",
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        nifty_df = extract_ticker_df(nifty_raw, "^NSEI")

    except Exception as exc:
        logger.error(
            "Error fetching ^NSEI for market holiday check: %s",
            exc,
        )
        return False, display_date, "unknown"

    if nifty_df is None or nifty_df.empty:
        logger.warning(
            "^NSEI returned empty data; treating as market closed / unavailable."
        )
        return False, display_date, "none"

    last_idx = nifty_df.index[-1]

    if last_idx.tzinfo is not None:
        last_candle_date = last_idx.tz_convert(IST).date()
    else:
        last_candle_date = last_idx.date()

    latest_candle_str = last_candle_date.strftime("%d-%b-%Y")

    logger.info(
        "IST Today: %s | Latest ^NSEI candle date: %s",
        today_ist_date,
        last_candle_date,
    )

    return (
        last_candle_date == today_ist_date,
        display_date,
        latest_candle_str,
    )


def consecutive_below_200dma(
    close_series: pd.Series,
    dma200_series: pd.Series,
) -> int:

    valid = pd.DataFrame(
        {"close": close_series, "dma200": dma200_series}
    ).dropna()

    count = 0

    for c, m in zip(
        reversed(valid["close"].tolist()),
        reversed(valid["dma200"].tolist()),
    ):
        if c < m:
            count += 1
        else:
            break

    return count


def pct_diff(val: float, ref: float) -> float:
    if ref == 0:
        return 0.0

    return ((val - ref) / ref) * 100.0


def evaluate_compounder(
    ticker: str,
    df: pd.DataFrame,
) -> Optional[Dict[str, Any]]:

    work = df.copy()

    work["dma_50"] = work["Close"].rolling(window=50).mean()
    work["dma_200"] = work["Close"].rolling(window=200).mean()

    work = work.dropna(subset=["dma_50", "dma_200"])

    if len(work) < 6:
        return None

    latest = work.iloc[-1]
    dma200_5d_ago = work.iloc[-6]["dma_200"]

    cond_trend = (
        latest["Close"] > latest["dma_200"]
        and latest["dma_200"] > dma200_5d_ago
    )

    cond_pullback = (
        latest["Low"] <= latest["dma_50"] * 1.01
        and latest["Close"] >= latest["dma_50"] * 0.99
    )

    cond_green = latest["Close"] > latest["Open"]

    if cond_trend and cond_pullback and cond_green:
        return {
            "type": "BUY",
            "ticker": ticker,
            "close": float(latest["Close"]),
            "dma_50": float(latest["dma_50"]),
            "dma_200": float(latest["dma_200"]),
        }

    return None


def evaluate_cyclical_psu(
    ticker: str,
    df: pd.DataFrame,
) -> Optional[Dict[str, Any]]:

    work = df.copy()

    work["dma_50"] = work["Close"].rolling(window=50).mean()
    work["dma_200"] = work["Close"].rolling(window=200).mean()

    work = work.dropna(subset=["dma_50", "dma_200"])

    if work.empty:
        return None

    latest = work.iloc[-1]

    if not (latest["Close"] < latest["dma_200"]):
        return None

    streak = consecutive_below_200dma(
        work["Close"],
        work["dma_200"],
    )

    base_alert = {
        "ticker": ticker,
        "close": float(latest["Close"]),
        "dma_50": float(latest["dma_50"]),
        "dma_200": float(latest["dma_200"]),
        "streak_days": streak,
    }

    if streak >= 10:
        base_alert["type"] = "SELL"
        return base_alert

    if 1 <= streak <= 9:
        base_alert["type"] = "WARNING"
        return base_alert

    return None


def compute_weekly_snapshot(
    ticker: str,
    df: pd.DataFrame,
) -> Optional[Dict[str, Any]]:

    work = df.copy()

    work["dma_50"] = work["Close"].rolling(window=50).mean()
    work["dma_200"] = work["Close"].rolling(window=200).mean()

    work = work.dropna(subset=["dma_50", "dma_200"])

    if work.empty:
        return None

    latest = work.iloc[-1]

    close_val = float(latest["Close"])
    d50 = float(latest["dma_50"])
    d200 = float(latest["dma_200"])

    streak = consecutive_below_200dma(
        work["Close"],
        work["dma_200"],
    )

    return {
        "ticker": ticker,
        "close": close_val,
        "dma_50": d50,
        "dma_200": d200,
        "pct_50": pct_diff(close_val, d50),
        "pct_200": pct_diff(close_val, d200),
        "below_200_days": streak,
    }


def format_signal_line(item: Dict[str, Any]) -> str:

    close_val = item["close"]
    d50 = item["dma_50"]
    d200 = item["dma_200"]

    pct_50 = pct_diff(close_val, d50)
    pct_200 = pct_diff(close_val, d200)

    extra = ""

    if item["type"] in ("WARNING", "SELL"):
        extra = (
            f" | Below 200-DMA: *{item['streak_days']}d*"
        )

    return (
        f"• *{item['ticker']}* — Close: `₹{close_val:,.2f}` | "
        f"50-DMA: `₹{d50:,.2f}` (`{pct_50:+.2f}%`) | "
        f"200-DMA: `₹{d200:,.2f}` (`{pct_200:+.2f}%`){extra}"
    )


def format_weekly_line(item: Dict[str, Any]) -> str:

    streak_note = (
        f" | <200d: *{item['below_200_days']}d*"
        if item["below_200_days"] > 0
        else ""
    )

    return (
        f"• *{item['ticker']}* `₹{item['close']:,.2f}` | "
        f"50d: `{item['pct_50']:+.2f}%` | "
        f"200d: `{item['pct_200']:+.2f}%`{streak_note}"
    )


def build_telegram_message(
    report_label: str,
    buys: List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
    sells: List[Dict[str, Any]],
    forced: bool = False,
) -> str:

    prefix = "[FORCED TEST] " if forced else ""

    if not buys and not warnings and not sells:
        return (
            f"{prefix}EOD Scan Complete ({report_label}): "
            "No Buy/Sell signals triggered today."
        )

    lines: List[str] = [
        f"*{prefix}NSE EOD Scanner Report ({report_label})*"
    ]

    if buys:
        lines.append(
            "\n*BUY Signals (Compounders — 50-DMA Pullback)*"
        )
        lines.extend(format_signal_line(b) for b in buys)

    if warnings:
        lines.append(
            "\n*WARNING Alerts (Cyclicals/PSU — <200-DMA, 1–9d)*"
        )
        lines.extend(format_signal_line(w) for w in warnings)

    if sells:
        lines.append(
            "\n*SELL Signals (Cyclicals/PSU — <200-DMA >=10d)*"
        )
        lines.extend(format_signal_line(s) for s in sells)

        lines.append(
            "\n_Tax Note: If held >12 months, check your ₹1.25 Lakh "
            "annual LTCG tax-free harvesting limit (per PAN) before realizing gains._"
        )

    return "\n".join(lines)


def build_weekly_summary_message(
    report_label: str,
    compounder_rows: List[Dict[str, Any]],
    cyclical_rows: List[Dict[str, Any]],
    skipped_tickers: List[str],
    forced: bool = False,
) -> str:

    prefix = "[FORCED TEST] " if forced else ""

    lines: List[str] = [
        f"*{prefix}Weekly Watchlist MA Summary ({report_label})*",
        "_Distance shown as % above (+) or below (-) 50-DMA and 200-DMA._",
    ]

    if compounder_rows:
        lines.append("\n*Compounders*")
        lines.extend(
            format_weekly_line(r) for r in compounder_rows
        )

    if cyclical_rows:
        lines.append("\n*Cyclicals & PSU*")
        lines.extend(
            format_weekly_line(r) for r in cyclical_rows
        )

    if skipped_tickers:
        lines.append(
            f"\n_Skipped (no/short data): {', '.join(skipped_tickers)}_"
        )

    return "\n".join(lines)


def build_error_message(
    exc: Exception,
    tb_str: str,
) -> str:

    now_ist = datetime.now(IST).strftime("%d-%b-%Y %H:%M IST")

    run_url = ""

    server_url = os.getenv("GITHUB_SERVER_URL", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    run_id = os.getenv("GITHUB_RUN_ID", "").strip()

    if server_url and repo and run_id:
        run_url = (
            f"\nRun Log: {server_url}/{repo}/actions/runs/{run_id}"
        )

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

    safe_err = (
        str(exc).replace(token, "[REDACTED]")
        if token else str(exc)
    )

    safe_tb = (
        tb_str.replace(token, "[REDACTED]")
        if token else tb_str
    )

    short_tb = "\n".join(
        safe_tb.strip().splitlines()[-6:]
    )

    return (
        f"NSE EOD Scanner ERROR ({now_ist})\n"
        f"Exception: {type(exc).__name__}: {safe_err}\n"
        f"Recent Trace:\n{short_tb}{run_url}"
    )


def split_message(
    text: str,
    limit: int = TELEGRAM_MAX_LEN,
) -> List[str]:

    if len(text) <= limit:
        return [text]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in text.splitlines():
        line_len = len(line) + 1

        if current_len + line_len > limit and current:
            chunks.append("\n".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("\n".join(current))

    return chunks


def send_telegram_message(
    text: str,
    token: str,
    chat_id: str,
    plain_only: bool = False,
) -> None:

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    for part in split_message(text):

        if plain_only:
            payload = {
                "chat_id": chat_id,
                "text": part,
                "disable_web_page_preview": True,
            }

            resp = requests.post(
                url,
                json=payload,
                timeout=20,
            )
            resp.raise_for_status()
            continue

        payload = {
            "chat_id": chat_id,
            "text": part,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }

        resp = requests.post(
            url,
            json=payload,
            timeout=20,
        )

        if not resp.ok:
            logger.warning(
                "Markdown send failed (%s); retrying as plain text.",
                resp.text,
            )

            plain_payload = {
                "chat_id": chat_id,
                "text": (
                    part.replace("*", "")
                    .replace("`", "")
                    .replace("_", "")
                ),
                "disable_web_page_preview": True,
            }

            resp2 = requests.post(
                url,
                json=plain_payload,
                timeout=20,
            )
            resp2.raise_for_status()


def notify_error_if_configured(
    exc: Exception,
    tb_str: str,
) -> None:

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if not bot_token or not chat_id:
        logger.error(
            "Cannot send error alert: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing."
        )
        return

    try:
        err_msg = build_error_message(exc, tb_str)

        send_telegram_message(
            err_msg,
            bot_token,
            chat_id,
            plain_only=True,
        )

        logger.info("Error alert sent to Telegram.")

    except Exception as notify_exc:
        logger.error(
            "Failed to send error alert to Telegram: %s",
            notify_exc,
        )


def run_scanner(
    weekly: bool = False,
    force: bool = False,
) -> int:

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if not bot_token or not chat_id:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables."
        )

    has_today_candle, display_date, latest_candle_str = (
        check_market_candle_ist()
    )

    # IMPORTANT WEEKEND FIX:
    # Daily scan skips closed-market days.
    # Weekly summary continues using the latest available trading data.
    if not has_today_candle and not force and not weekly:
        logger.info(
            "Indian market did not print a completed candle for %s today. "
            "Skipping daily scan.",
            display_date,
        )
        return 0

    report_label = (
        display_date
        if has_today_candle
        else f"{display_date} | Latest Candle: {latest_candle_str}"
    )

    config = load_config("config.yaml")

    all_tickers = list(
        dict.fromkeys(
            config["compounders"] + config["cyclicals_psu"]
        )
    )

    market_data = download_batch_data(all_tickers)

    skipped_tickers = [
        t for t in all_tickers if t not in market_data
    ]

    if weekly:

        compounder_rows: List[Dict[str, Any]] = []
        cyclical_rows: List[Dict[str, Any]] = []

        for ticker in config["compounders"]:
            df = market_data.get(ticker)

            if df is not None:
                snap = compute_weekly_snapshot(ticker, df)

                if snap:
                    compounder_rows.append(snap)

        for ticker in config["cyclicals_psu"]:
            df = market_data.get(ticker)

            if df is not None:
                snap = compute_weekly_snapshot(ticker, df)

                if snap:
                    cyclical_rows.append(snap)

        message = build_weekly_summary_message(
            report_label,
            compounder_rows,
            cyclical_rows,
            skipped_tickers,
            forced=force,
        )

        logger.info(
            "Weekly summary prepared — Compounders: %d, "
            "Cyclicals/PSU: %d, Skipped: %d",
            len(compounder_rows),
            len(cyclical_rows),
            len(skipped_tickers),
        )

        send_telegram_message(
            message,
            bot_token,
            chat_id,
        )

        logger.info(
            "Weekly Telegram summary sent successfully."
        )

        return 0

    buys: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    sells: List[Dict[str, Any]] = []

    for ticker in config["compounders"]:
        df = market_data.get(ticker)

        if df is None:
            continue

        sig = evaluate_compounder(ticker, df)

        if sig:
            buys.append(sig)

    for ticker in config["cyclicals_psu"]:
        df = market_data.get(ticker)

        if df is None:
            continue

        sig = evaluate_cyclical_psu(ticker, df)

        if sig:
            if sig["type"] == "SELL":
                sells.append(sig)
            elif sig["type"] == "WARNING":
                warnings.append(sig)

    message = build_telegram_message(
        report_label,
        buys,
        warnings,
        sells,
        forced=force,
    )

    logger.info(
        "Signals found — BUY: %d, WARNING: %d, SELL: %d",
        len(buys),
        len(warnings),
        len(sells),
    )

    send_telegram_message(
        message,
        bot_token,
        chat_id,
    )

    logger.info("Telegram notification sent successfully.")

    return 0


def main() -> int:

    args = parse_args()

    try:
        return run_scanner(
            weekly=args.weekly,
            force=args.force,
        )

    except Exception as exc:
        tb_str = traceback.format_exc()

        logger.error(
            "Scanner failed with exception:\n%s",
            tb_str,
        )

        notify_error_if_configured(exc, tb_str)

        return 1


if __name__ == "__main__":
    sys.exit(main())
