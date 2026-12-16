"""
Sector and universe lookup helpers for the swing scanner.

This module does not infer or reclassify sectors. It uses the sector,
index, and market-cap labels already supplied in swing/data/universe.csv.

Public functions:
    load_universe(csv_path, expected_count=None)
    get_stock_metadata(universe, symbol)
    get_effective_sector_profile(sector, profiles_config)
    validate_sector_profiles(universe, profiles_config)

The returned sector profile is a deep merge of `defaults` plus the matching
entry in `sector_profiles`. Unknown sectors use defaults and are reported
by validate_sector_profiles().
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import pandas as pd
import yaml


REQUIRED_UNIVERSE_COLUMNS = {
    "symbol",
    "company_name",
    "sector",
    "index",
    "market_cap_category",
    "nse_symbol",
    "isin_code",
}


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recursively merge override values into a copy of base."""
    result: Dict[str, Any] = deepcopy(dict(base))

    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)

    return result


def load_universe(
    csv_path: str | Path = "swing/data/universe.csv",
    expected_count: Optional[int] = 150,
) -> pd.DataFrame:
    """
    Load and validate the supplied stock universe.

    Validation checks required columns, blank values, unique Yahoo Finance
    symbols, unique NSE symbols, and the optional expected row count.
    The source sector/index/category labels are preserved as-is.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Universe CSV not found: {path}")

    universe = pd.read_csv(path, dtype=str, keep_default_na=False)

    missing = sorted(REQUIRED_UNIVERSE_COLUMNS.difference(universe.columns))
    if missing:
        raise ValueError(
            "Universe CSV is missing required columns: " + ", ".join(missing)
        )

    for column in REQUIRED_UNIVERSE_COLUMNS:
        universe[column] = universe[column].astype(str).str.strip()

    blank_rows = universe[list(REQUIRED_UNIVERSE_COLUMNS)].eq("").any(axis=1)
    if blank_rows.any():
        row_numbers = (universe.index[blank_rows] + 2).tolist()
        raise ValueError(
            "Universe CSV contains blank required values on CSV rows: "
            + ", ".join(map(str, row_numbers[:20]))
        )

    if universe["symbol"].duplicated().any():
        duplicates = universe.loc[
            universe["symbol"].duplicated(keep=False), "symbol"
        ].tolist()
        raise ValueError(f"Duplicate Yahoo Finance symbols: {duplicates}")

    if universe["nse_symbol"].duplicated().any():
        duplicates = universe.loc[
            universe["nse_symbol"].duplicated(keep=False), "nse_symbol"
        ].tolist()
        raise ValueError(f"Duplicate NSE symbols: {duplicates}")

    if expected_count is not None and len(universe) != int(expected_count):
        raise ValueError(
            f"Expected {expected_count} stocks but found {len(universe)}."
        )

    invalid_symbols = universe.loc[
        ~universe["symbol"].str.endswith(".NS"), "symbol"
    ].tolist()
    if invalid_symbols:
        raise ValueError(
            "Expected Yahoo Finance NSE symbols ending in '.NS': "
            + ", ".join(invalid_symbols[:20])
        )

    return universe


def load_sector_profiles(
    yaml_path: str | Path = "swing/sector_profiles.yaml",
) -> Dict[str, Any]:
    """Load sector profiles YAML and validate its top-level sections."""
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sector profiles YAML not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError("Sector profiles YAML must contain a mapping/object.")

    defaults = config.get("defaults", {})
    profiles = config.get("sector_profiles", {})

    if not isinstance(defaults, dict) or not isinstance(profiles, dict):
        raise ValueError(
            "Sector profiles YAML must have mapping sections "
            "'defaults' and 'sector_profiles'."
        )

    return config


def get_stock_metadata(
    universe: pd.DataFrame,
    symbol: str,
) -> Dict[str, str]:
    """Return the supplied metadata row for one Yahoo Finance symbol."""
    if "symbol" not in universe.columns:
        raise ValueError("Universe DataFrame must contain a 'symbol' column.")

    requested = str(symbol).strip().upper()
    matches = universe.loc[
        universe["symbol"].astype(str).str.upper() == requested
    ]

    if matches.empty:
        raise KeyError(f"Symbol not found in supplied universe: {requested}")

    if len(matches) > 1:
        raise ValueError(f"Symbol appears more than once in universe: {requested}")

    row = matches.iloc[0]
    return {column: str(row[column]) for column in universe.columns}


def get_effective_sector_profile(
    sector: Optional[str],
    profiles_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Combine shared defaults and the exact sector profile.

    No fuzzy matching is used: the sector label must match the universe value.
    An unknown sector receives defaults; callers can inspect validation output.
    """
    defaults = profiles_config.get("defaults", {}) or {}
    all_profiles = profiles_config.get("sector_profiles", {}) or {}

    if not isinstance(defaults, Mapping) or not isinstance(all_profiles, Mapping):
        raise ValueError("Invalid sector profiles configuration structure.")

    override = all_profiles.get(str(sector).strip(), {}) if sector else {}
    if override and not isinstance(override, Mapping):
        raise ValueError(f"Sector profile for {sector!r} must be a mapping.")

    return _deep_merge(defaults, override or {})


def validate_sector_profiles(
    universe: pd.DataFrame,
    profiles_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Compare exact sector labels in the universe with configured profiles.

    Unknown sector names are not fatal because defaults can be used, but are
    returned explicitly so the maintainer can decide whether to add a profile.
    """
    if "sector" not in universe.columns:
        raise ValueError("Universe DataFrame must contain a 'sector' column.")

    profile_names = set(
        (profiles_config.get("sector_profiles", {}) or {}).keys()
    )
    universe_sectors = sorted(
        set(universe["sector"].astype(str).str.strip())
    )

    configured = [sector for sector in universe_sectors if sector in profile_names]
    unknown = [sector for sector in universe_sectors if sector not in profile_names]

    return {
        "universe_sector_count": len(universe_sectors),
        "configured_sector_count": len(configured),
        "configured_sectors": configured,
        "unknown_sectors_using_defaults": unknown,
        "all_sectors_configured": len(unknown) == 0,
    }


def build_stock_profile(
    universe: pd.DataFrame,
    symbol: str,
    profiles_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Return stock metadata plus its effective sector thresholds.

    Shape:
        {
            "stock": {...universe columns...},
            "sector_profile": {...defaults merged with sector override...}
        }
    """
    metadata = get_stock_metadata(universe, symbol)
    profile = get_effective_sector_profile(
        metadata.get("sector"),
        profiles_config,
    )

    return {
        "stock": metadata,
        "sector_profile": profile,
    }
