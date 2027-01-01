"""Post-scan integration runner: Telegram alerts, Google Sheets logging, Kite sync.

Run after swing_engine.py:
    python -m swing.integrations.run_sync

This does not place, modify, or cancel broker orders.
"""
from __future__ import annotations

import csv
import logging
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from .google_sheets import GoogleSheets, GoogleSheetsAPIError, SheetsConfigError
from .kite_readonly import KiteReadOnlyClient, KiteConfigError
from .reconcile import build_kite_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "swing" / "output"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _telegram_send(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        logging.warning("Telegram credentials missing; notification skipped.")
        return False
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": message[:3900]},
        timeout=20,
    )
    response.raise_for_status()
    return bool(response.json().get("ok"))


def _signal_message(s: dict) -> str:
    target = ""
    try:
        entry = float(s.get("entry_reference_price") or s.get("close"))
        stop = float(s.get("initial_stop"))
        target = f"\n2R review target: ₹{entry + 2 * (entry - stop):.2f}"
    except (TypeError, ValueError):
        pass
    return (
        f"SWING {s.get('strategy')} CANDIDATE\n"
        f"{s.get('symbol')} | {s.get('company_name')}\n"
        f"Date: {s.get('signal_date')} | Candle: {s.get('signal_date')}\n"
        f"Entry reference: ₹{s.get('entry_reference_price') or s.get('close')}\n"
        f"Initial stop: ₹{s.get('initial_stop')}{target}\n"
        f"Quantity: {s.get('proposed_quantity')} | Risk: ₹{s.get('proposed_trade_risk_inr')}\n"
        f"Risk status: {s.get('risk_status')}\n"
        f"Research candidate only. No broker order placed."
    )


def _exit_message(e: dict) -> str:
    return (
        f"SWING POSITION REVIEW: {e.get('event')}\n"
        f"{e.get('symbol')} | Date: {e.get('signal_date')}\n"
        f"Last close: ₹{e.get('last_close')} | Stop: ₹{e.get('initial_stop')}\n"
        f"2R target: ₹{e.get('target_price')}\n"
        f"{e.get('reason')}\nNo broker order placed."
    )


def _append_unique_verified(sheet: GoogleSheets, a1_range: str, rows: list[list], label: str) -> tuple[int, int]:
    """Append deduplicated rows, then verify them by reading the sheet."""
    if not rows:
        logging.info(
            "Google Sheets %s | prepared=0 | appended=0 | verified=0",
            label,
        )
        return 0, 0

    expected_keys = {
        str(row[0]).strip()
        for row in rows
        if row and str(row[0]).strip()
    }

    appended = sheet.append_unique(a1_range, rows, 0)

    saved_rows = sheet.read(a1_range)
    saved_keys = {
        str(row[0]).strip()
        for row in saved_rows[1:]
        if row and str(row[0]).strip()
    } if saved_rows else set()

    verified = expected_keys.intersection(saved_keys)
    missing = expected_keys.difference(saved_keys)

    logging.info(
        "Google Sheets %s | prepared=%d | appended=%d | verified=%d | missing=%d",
        label,
        len(rows),
        appended,
        len(verified),
        len(missing),
    )

    if missing:
        raise RuntimeError(
            f"Google Sheets {label} write verification failed: "
            f"{len(missing)} row(s) missing."
        )

    return appended, len(verified)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    signals = _read_csv(OUT / "latest_signals.csv")
    exits = _read_csv(OUT / "latest_exit_events.csv")
    run_type = os.getenv("GITHUB_EVENT_NAME", "local")
    run_id = os.getenv("GITHUB_RUN_ID", "local")
    send_telegram = os.getenv("SEND_TELEGRAM", "false").lower() == "true"

    try:
        sheet = GoogleSheets()
    except SheetsConfigError as exc:
        logging.error("Google Sheets unavailable: %s", exc)
        return 2

    # Read existing IDs before delivery so reruns don't resend an already
    # logged Telegram alert for the same signal/event.
    try:
        existing_alert_rows = sheet.read("Alert_Log!A4:K1004")
        known_alert_ids = {
            str(row[0]).strip()
            for row in existing_alert_rows[1:]
            if row and str(row[0]).strip()
        } if existing_alert_rows else set()
    except GoogleSheetsAPIError as exc:
        logging.error("Could not read alert history from Google Sheets: %s", exc)
        return 2
    except Exception as exc:
        # Avoid printing exception text: request exceptions can contain URLs
        # with the spreadsheet ID or other resource identifiers.
        logging.error("Could not read alert history from Google Sheets: %s", type(exc).__name__)
        return 2

    signal_rows = []
    alert_rows = []
    messages = []

    for s in signals:
        signal_id = f"{s.get('signal_date')}|{s.get('symbol')}|{s.get('strategy')}"
        try:
            entry_ref = float(s.get("entry_reference_price") or s.get("close"))
            stop_ref = float(s.get("initial_stop"))
            target_2r = round(entry_ref + 2 * (entry_ref - stop_ref), 2)
        except (TypeError, ValueError):
            entry_ref, target_2r = "", ""
        signal_rows.append([
            signal_id, s.get("signal_date"), run_type, s.get("symbol"),
            s.get("company_name"), s.get("sector"), s.get("strategy"),
            s.get("close"), s.get("initial_stop"),
            target_2r, s.get("stop_distance_pct"), s.get("proposed_quantity"),
            "NEW", s.get("signal_date"), "CANDLE_DATE_NOT_EXPOSED_BY_ENGINE",
            s.get("reason"), "PENDING", "NOT_APPLICABLE",
        ])
        if s.get("risk_status") == "APPROVED":
            messages.append((signal_id, s.get("symbol", ""), "ENTRY_SIGNAL", _signal_message(s)))

    for e in exits:
        alert_id = f"{e.get('signal_date')}|{e.get('symbol')}|{e.get('event')}"
        messages.append((alert_id, e.get("symbol", ""), "EXIT_REVIEW", _exit_message(e)))

    # Send only new, eligible Telegram alerts. Sheets is the dedupe ledger.
    delivery_by_alert = {}
    for alert_id, symbol, event_type, message in messages:
        if alert_id in known_alert_ids:
            continue
        if send_telegram:
            try:
                status = "SENT" if _telegram_send(message) else "SKIPPED"
            except Exception as exc:
                logging.error("Telegram send failed for %s: %s", symbol, type(exc).__name__)
                status = "FAILED"
        else:
            status = "SKIPPED"
        delivery_by_alert[alert_id] = status
        alert_rows.append([
            alert_id, now, "TELEGRAM", event_type, symbol, alert_id,
            message, status, "", "NO", f"run_id={run_id}",
        ])

    for row in signal_rows:
        row[16] = delivery_by_alert.get(str(row[0]), "SKIPPED_DUPLICATE_OR_NOT_APPROVED")

    try:
        if signal_rows:
            _append_unique_verified(
                    sheet, "Signals!A4:R1004", signal_rows, "Signals"
            )
        if alert_rows:
            _append_unique_verified(
                sheet, "Alert_Log!A4:K1004", alert_rows, "Alert_Log"
            )

        # Optional Kite snapshot. A missing/expired daily token is a skip,
        # not a reason to fail scanner signals or Google Sheets delivery.
        try:
            kite = KiteReadOnlyClient()
            portfolio = kite.read_portfolio()
            trades_rows = sheet.read("Trades!A4:W504")
            kite_rows = build_kite_rows(portfolio, trades_rows)
            if kite_rows:
                sheet.append("Kite_Reconciliation!A4:M504", kite_rows)
            logging.info("Kite read-only sync completed: %d reconciliation rows.", len(kite_rows))
        except KiteConfigError as exc:
            logging.info("Kite sync skipped: %s", exc)
        except Exception as exc:
            logging.error("Kite read-only sync failed: %s", type(exc).__name__)
            sheet.append("Alert_Log!A4:K1004", [[
                f"{now}|KITE_SYNC_ERROR", now, "GOOGLE_SHEETS",
                "KITE_SYNC_ERROR", "", "", "Kite read-only sync failed.",
                "FAILED", "", "NO", f"run_id={run_id}",
            ]])

    except GoogleSheetsAPIError as exc:
        logging.error("Google Sheets write failed: %s", exc)
        return 2
    except Exception as exc:
        # Unexpected request exceptions can contain resource URLs; log only type.
        logging.error("Google Sheets write failed: %s", type(exc).__name__)
        return 2

    sent = sum(1 for row in alert_rows if row[7] == "SENT")
    failed = sum(1 for row in alert_rows if row[7] == "FAILED")
    logging.info(
        "Integration complete | signals=%d | exit_events=%d | telegram_enabled=%s | telegram_sent=%d | telegram_failed=%d",
        len(signals), len(exits), send_telegram, sent, failed
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
