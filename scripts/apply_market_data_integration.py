from pathlib import Path
import re

path = Path("swing/swing_engine.py")
if not path.is_file():
    raise SystemExit("Run from repository root; swing/swing_engine.py not found.")
text = path.read_text(encoding="utf-8")
original = text

for anchor, addition in [
    ("    from .indicators import add_indicators\n",
     "    from .market_data import load_holidays, normalize_ohlcv_frame, validate_daily_frame\n"),
    ("    from indicators import add_indicators\n",
     "    from market_data import load_holidays, normalize_ohlcv_frame, validate_daily_frame\n"),
]:
    if addition not in text:
        if anchor not in text:
            raise SystemExit(f"Missing import anchor: {anchor.strip()}")
        text = text.replace(anchor, anchor + addition, 1)

if "data_quality_path = _resolve_path(" not in text:
    pattern = re.compile(r'(    exit_events_path = _resolve_path\(.*?\n    \)\n)', re.DOTALL)
    match = pattern.search(text)
    if not match:
        raise SystemExit("Missing exit_events_path anchor.")
    addition = match.group(1) + '''    data_quality_path = _resolve_path(
        root, str(output_config.get(
            "data_quality_csv", "swing/output/data_quality.csv"
        )),
    )
'''
    text = text[:match.start()] + addition + text[match.end():]

start_marker = '    min_bars = int(data_config.get("minimum_history_bars", 220))\n'
end_marker = "    # Evaluate exits for recorded positions, including holdings outside the\n"
start = text.find(start_marker)
end = text.find(end_marker, start)
if start < 0 or end < 0:
    raise SystemExit("Missing validation-loop boundaries.")

new_block = '''    min_bars = int(data_config.get("minimum_history_bars", 220))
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

'''
text = text[:start] + new_block + text[end:]

if '"data_quality": str(data_quality_path)' not in text:
    anchor = '            "latest_exit_events": str(exit_events_path),\n'
    if anchor not in text:
        raise SystemExit("Missing summary output-files anchor.")
    text = text.replace(anchor, anchor + '            "data_quality": str(data_quality_path),\n', 1)

if text == original:
    raise SystemExit("No changes applied.")
path.write_text(text, encoding="utf-8")
print("Integrated market-data validation into swing/swing_engine.py")
print("Configure the NSE holiday calendar before running the scanner.")
