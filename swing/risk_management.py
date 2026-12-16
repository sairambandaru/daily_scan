"""
Position sizing and portfolio-risk checks for the swing scanner.

This module calculates a proposed quantity for a candidate signal. It does
not place broker orders and does not read or modify broker holdings.

Public entry point:
    calculate_position_size(
        symbol,
        entry_price,
        initial_stop,
        swing_config,
        account_equity_inr=None,
        existing_positions=None,
        sector_profile=None,
    )

The proposed quantity is floored to a whole share. Risk is calculated as:
    (entry_price - initial_stop) * quantity

For existing positions, portfolio open risk uses each position's recorded
initial entry-to-stop risk. This is a conservative, static risk measure; it
does not account for stop changes, gaps, slippage, taxes, or execution costs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional


def _positive_number(value: Any, field_name: str) -> float:
    """Convert a value to a finite positive float or raise ValueError."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a number") from None

    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field_name} must be greater than zero")

    return number


def _optional_positive_number(value: Any, field_name: str) -> Optional[float]:
    if value is None or value == "":
        return None
    return _positive_number(value, field_name)


def _iter_positions(
    existing_positions: Optional[Iterable[Mapping[str, Any]]],
) -> list[Mapping[str, Any]]:
    """Normalise existing positions to a list of mapping objects."""
    if existing_positions is None:
        return []

    if hasattr(existing_positions, "to_dict") and hasattr(existing_positions, "iterrows"):
        # Support a pandas DataFrame without making pandas a hard dependency.
        return existing_positions.to_dict(orient="records")

    result = list(existing_positions)
    for index, position in enumerate(result):
        if not isinstance(position, Mapping):
            raise ValueError(
                f"Existing position at index {index} must be a mapping"
            )
    return result


def calculate_existing_portfolio_risk(
    existing_positions: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Calculate count and total initial risk for recorded long positions.

    Blank rows are ignored. A non-empty row with invalid risk fields raises
    ValueError rather than silently understating the portfolio's risk.
    """
    positions = _iter_positions(existing_positions)
    total_risk_inr = 0.0
    open_symbols = []

    for index, position in enumerate(positions):
        symbol = str(position.get("symbol", "")).strip()
        if not symbol or symbol.lower() == "nan":
            continue

        entry = _positive_number(
            position.get("entry_price"), f"existing_positions[{index}].entry_price"
        )
        stop = _positive_number(
            position.get("initial_stop"), f"existing_positions[{index}].initial_stop"
        )
        quantity = _positive_number(
            position.get("quantity"), f"existing_positions[{index}].quantity"
        )

        if stop >= entry:
            raise ValueError(
                f"{symbol}: initial_stop must be below entry_price for a long position"
            )

        total_risk_inr += (entry - stop) * quantity
        open_symbols.append(symbol)

    return {
        "open_position_count": len(open_symbols),
        "open_symbols": open_symbols,
        "existing_initial_risk_inr": round(total_risk_inr, 2),
    }


def calculate_position_size(
    symbol: str,
    entry_price: float,
    initial_stop: float,
    swing_config: Mapping[str, Any],
    account_equity_inr: Optional[float] = None,
    existing_positions: Optional[Iterable[Mapping[str, Any]]] = None,
    sector_profile: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calculate an integer share quantity and validate portfolio risk limits.

    `account_equity_inr` overrides risk.account_equity_inr in swing_config.
    If neither is set, the function raises ValueError; it never guesses equity.

    `sector_profile` should be the effective profile after merging global
    defaults and the stock's sector-specific overrides.
    """
    symbol = str(symbol).strip()
    if not symbol:
        raise ValueError("symbol is required")

    entry = _positive_number(entry_price, "entry_price")
    stop = _positive_number(initial_stop, "initial_stop")

    if stop >= entry:
        raise ValueError(
            "initial_stop must be below entry_price for a long position"
        )

    risk_config = (swing_config or {}).get("risk", {}) or {}

    configured_equity = account_equity_inr
    if configured_equity is None:
        configured_equity = risk_config.get("account_equity_inr")

    equity = _positive_number(configured_equity, "account_equity_inr")

    risk_per_trade_pct = float(risk_config.get("risk_per_trade_pct", 0.5))
    max_total_open_risk_pct = float(
        risk_config.get("max_total_open_risk_pct", 4.0)
    )
    max_open_positions = int(risk_config.get("max_open_positions", 8))

    for field_name, value in (
        ("risk_per_trade_pct", risk_per_trade_pct),
        ("max_total_open_risk_pct", max_total_open_risk_pct),
    ):
        if not math.isfinite(value) or value <= 0 or value > 100:
            raise ValueError(f"{field_name} must be greater than 0 and at most 100")

    if max_open_positions < 1:
        raise ValueError("max_open_positions must be at least 1")

    distance_pct = ((entry - stop) / entry) * 100

    # Enforce the maximum stop distance from the merged sector profile.
    enforce_sector_stop_cap = bool(
        risk_config.get("max_initial_stop_pct_from_sector_profile", True)
    )
    sector_risk = ((sector_profile or {}).get("risk", {}) or {})
    max_initial_stop_pct = sector_risk.get("max_initial_stop_pct")

    if enforce_sector_stop_cap and max_initial_stop_pct is not None:
        max_stop_pct = float(max_initial_stop_pct)
        if not math.isfinite(max_stop_pct) or max_stop_pct <= 0:
            raise ValueError("sector max_initial_stop_pct must be positive")
        if distance_pct > max_stop_pct:
            return {
                "approved": False,
                "symbol": symbol,
                "reason": (
                    f"Stop distance {distance_pct:.2f}% exceeds the sector "
                    f"profile limit of {max_stop_pct:.2f}%."
                ),
                "entry_price": round(entry, 2),
                "initial_stop": round(stop, 2),
                "stop_distance_pct": round(distance_pct, 2),
                "proposed_quantity": 0,
            }

    portfolio = calculate_existing_portfolio_risk(existing_positions)
    open_count = portfolio["open_position_count"]
    existing_risk = float(portfolio["existing_initial_risk_inr"])

    if symbol in portfolio["open_symbols"]:
        return {
            "approved": False,
            "symbol": symbol,
            "reason": "A position for this symbol already exists in positions.csv.",
            "entry_price": round(entry, 2),
            "initial_stop": round(stop, 2),
            "proposed_quantity": 0,
            **portfolio,
        }

    if open_count >= max_open_positions:
        return {
            "approved": False,
            "symbol": symbol,
            "reason": (
                f"Maximum open positions reached ({open_count}/{max_open_positions})."
            ),
            "entry_price": round(entry, 2),
            "initial_stop": round(stop, 2),
            "proposed_quantity": 0,
            **portfolio,
        }

    per_trade_budget = equity * (risk_per_trade_pct / 100)
    portfolio_risk_cap = equity * (max_total_open_risk_pct / 100)
    remaining_portfolio_risk = max(0.0, portfolio_risk_cap - existing_risk)

    allowed_risk = min(per_trade_budget, remaining_portfolio_risk)
    risk_per_share = entry - stop
    quantity = math.floor(allowed_risk / risk_per_share)

    if quantity < 1:
        return {
            "approved": False,
            "symbol": symbol,
            "reason": (
                "Available risk budget is insufficient for one whole share, "
                "or the total portfolio risk limit has been reached."
            ),
            "entry_price": round(entry, 2),
            "initial_stop": round(stop, 2),
            "stop_distance_pct": round(distance_pct, 2),
            "risk_per_share_inr": round(risk_per_share, 2),
            "per_trade_risk_budget_inr": round(per_trade_budget, 2),
            "remaining_portfolio_risk_inr": round(
                remaining_portfolio_risk, 2
            ),
            "proposed_quantity": 0,
            **portfolio,
        }

    proposed_risk = risk_per_share * quantity
    position_value = entry * quantity
    total_projected_risk = existing_risk + proposed_risk

    return {
        "approved": True,
        "symbol": symbol,
        "entry_price": round(entry, 2),
        "initial_stop": round(stop, 2),
        "stop_distance_pct": round(distance_pct, 2),
        "risk_per_share_inr": round(risk_per_share, 2),
        "account_equity_inr": round(equity, 2),
        "risk_per_trade_pct": risk_per_trade_pct,
        "per_trade_risk_budget_inr": round(per_trade_budget, 2),
        "max_total_open_risk_pct": max_total_open_risk_pct,
        "portfolio_risk_cap_inr": round(portfolio_risk_cap, 2),
        "existing_initial_risk_inr": round(existing_risk, 2),
        "remaining_portfolio_risk_inr": round(remaining_portfolio_risk, 2),
        "allowed_risk_budget_inr": round(allowed_risk, 2),
        "proposed_quantity": int(quantity),
        "proposed_position_value_inr": round(position_value, 2),
        "proposed_trade_risk_inr": round(proposed_risk, 2),
        "projected_total_initial_risk_inr": round(total_projected_risk, 2),
        "projected_total_initial_risk_pct": round(
            (total_projected_risk / equity) * 100, 3
        ),
        "open_position_count_after_entry": open_count + 1,
        "status": "SIGNAL_ONLY_NO_ORDER_PLACED",
    }
