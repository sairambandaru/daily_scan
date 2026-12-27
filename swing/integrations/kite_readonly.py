"""Read-only Zerodha Kite Connect client. No order APIs are implemented."""
from __future__ import annotations

import os
from typing import Any
import requests

KITE_ROOT = "https://api.kite.trade"


class KiteConfigError(RuntimeError):
    pass


class KiteReadOnlyClient:
    def __init__(self):
        self.api_key = os.getenv("KITE_API_KEY", "").strip()
        self.access_token = os.getenv("KITE_ACCESS_TOKEN", "").strip()
        if not self.api_key or not self.access_token:
            raise KiteConfigError(
                "KITE_API_KEY or KITE_ACCESS_TOKEN is missing; Kite sync skipped."
            )
        self.session = requests.Session()
        self.session.headers.update({
            "X-Kite-Version": "3",
            "Authorization": f"token {self.api_key}:{self.access_token}",
        })

    def _get(self, endpoint: str) -> Any:
        response = self.session.get(f"{KITE_ROOT}{endpoint}", timeout=20)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError("Kite API returned an unsuccessful response.")
        return payload.get("data")

    def profile(self) -> dict:
        return self._get("/user/profile")

    def holdings(self) -> list[dict]:
        return self._get("/portfolio/holdings") or []

    def positions(self) -> dict:
        return self._get("/portfolio/positions") or {"net": [], "day": []}

    def read_portfolio(self) -> dict:
        """Fetch only profile, holdings and net/day positions."""
        return {
            "profile": self.profile(),
            "holdings": self.holdings(),
            "positions": self.positions(),
        }
