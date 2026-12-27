"""Google Sheets append/read helpers using a service-account JSON secret.

Required environment:
  GOOGLE_SHEETS_ID
  GOOGLE_SERVICE_ACCOUNT_JSON  (full service-account JSON; never commit it)
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterable, Sequence
from urllib.parse import quote

import google.auth.transport.requests
from google.oauth2 import service_account
import requests

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
API_ROOT = "https://sheets.googleapis.com/v4/spreadsheets"


class SheetsConfigError(RuntimeError):
    pass


class GoogleSheets:
    def __init__(self, spreadsheet_id: str | None = None):
        self.spreadsheet_id = spreadsheet_id or os.getenv("GOOGLE_SHEETS_ID", "").strip()
        raw_credentials = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
        if not self.spreadsheet_id:
            raise SheetsConfigError("GOOGLE_SHEETS_ID is not configured.")
        if not raw_credentials:
            raise SheetsConfigError("GOOGLE_SERVICE_ACCOUNT_JSON is not configured.")
        try:
            info = json.loads(raw_credentials)
            self.credentials = service_account.Credentials.from_service_account_info(
                info, scopes=SCOPES
            )
        except Exception as exc:
            raise SheetsConfigError(
                "GOOGLE_SERVICE_ACCOUNT_JSON is invalid or incomplete."
            ) from None
        self.session = requests.Session()

    def _headers(self) -> dict[str, str]:
        request = google.auth.transport.requests.Request()
        self.credentials.refresh(request)
        return {
            "Authorization": f"Bearer {self.credentials.token}",
            "Content-Type": "application/json",
        }

    def read(self, a1_range: str) -> list[list[Any]]:
        url = f"{API_ROOT}/{self.spreadsheet_id}/values/{quote(a1_range, safe='!:$')}"
        response = self.session.get(url, headers=self._headers(), timeout=30)
        response.raise_for_status()
        return response.json().get("values", [])

    def append(self, a1_range: str, rows: Sequence[Sequence[Any]]) -> int:
        if not rows:
            return 0
        url = (
            f"{API_ROOT}/{self.spreadsheet_id}/values/"
            f"{quote(a1_range, safe='!:$')}:append"
        )
        response = self.session.post(
            url,
            params={
                "valueInputOption": "RAW",
                "insertDataOption": "INSERT_ROWS",
            },
            headers=self._headers(),
            json={"majorDimension": "ROWS", "values": [list(row) for row in rows]},
            timeout=30,
        )
        response.raise_for_status()
        return int(response.json().get("updates", {}).get("updatedRows", 0))

    def append_unique(
        self,
        a1_range: str,
        rows: Sequence[Sequence[Any]],
        key_column_index: int = 0,
    ) -> int:
        """Append only rows whose first/key field is not already present."""
        existing = self.read(a1_range)
        known = {
            str(row[key_column_index]).strip()
            for row in existing[1:]
            if len(row) > key_column_index and str(row[key_column_index]).strip()
        } if existing else set()
        fresh = []
        for row in rows:
            key = str(row[key_column_index]).strip()
            if key and key not in known:
                fresh.append(list(row))
                known.add(key)
        return self.append(a1_range, fresh)
