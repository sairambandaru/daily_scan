"""Build read-only Kite holdings/positions rows and compare them with Trades."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any


def _key(exchange: str, symbol: str) -> str:
    return f"{str(exchange).upper()}:{str(symbol).upper()}"


def build_kite_rows(portfolio: dict, trades_rows: list[list[Any]]) -> list[list[Any]]:
    """Return rows matching the Kite_Reconciliation tab headers."""
    now = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    expected = defaultdict(list)

    # Trades tab columns: Trade_ID, Signal_ID, Symbol, Company, Strategy,
    # Entry_Date, Entry_Price, Initial_Stop, Current_Stop, Target_2R, Qty,
    # Initial_Risk_INR, Position_Value_INR, Status, ...
    for row in trades_rows[1:]:
        if len(row) < 14 or str(row[13]).upper() != "OPEN":
            continue
        symbol = str(row[2]).strip().upper()
        if symbol:
            expected[symbol].append(row)

    actual = []
    for h in portfolio.get("holdings", []):
        actual.append({
            "exchange": h.get("exchange", "NSE"),
            "symbol": h.get("tradingsymbol", ""),
            "quantity": int(h.get("quantity", 0) or 0) + int(h.get("t1_quantity", 0) or 0),
            "average_price": h.get("average_price", ""),
            "last_price": h.get("last_price", ""),
            "product": "HOLDING",
            "pnl": h.get("pnl", ""),
        })

    positions = portfolio.get("positions", {}) or {}
    for p in positions.get("net", []):
        if int(p.get("quantity", 0) or 0) == 0:
            continue
        actual.append({
            "exchange": p.get("exchange", ""),
            "symbol": p.get("tradingsymbol", ""),
            "quantity": p.get("quantity", 0),
            "average_price": p.get("average_price", ""),
            "last_price": p.get("last_price", ""),
            "product": p.get("product", ""),
            "pnl": p.get("pnl", ""),
        })

    result = []
    for item in actual:
        symbol = str(item["symbol"]).upper()
        matches = expected.get(symbol, [])
        status = "UNTRACKED_BROKER_POSITION" if not matches else "MATCHED_SYMBOL_REVIEW_QTY_PRICE"
        matched_trade_id = str(matches[0][0]) if matches else ""
        result.append([
            now, "KITE_READ_ONLY", item["exchange"], symbol, "",
            item["product"], item["quantity"], item["average_price"],
            item["last_price"], status, matched_trade_id, item["pnl"],
            "Read-only reconciliation. Compare quantities/average prices; no orders placed.",
        ])

    tracked_symbols = set(expected)
    broker_symbols = {str(x["symbol"]).upper() for x in actual}
    for symbol in sorted(tracked_symbols - broker_symbols):
        for trade in expected[symbol]:
            result.append([
                now, "TRACKER_ONLY", "NSE", symbol, "", "", 0, "", "",
                "NOT_FOUND_AT_BROKER", str(trade[0]), "",
                "Open tracker trade not found in current Kite holdings/net positions.",
            ])
    return result
