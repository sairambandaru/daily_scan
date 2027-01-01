"""Safe Google Sheets connectivity and write/readback test."""

from datetime import datetime
from zoneinfo import ZoneInfo
from uuid import uuid4

from .google_sheets import GoogleSheets


def main():
    sheet = GoogleSheets()

    test_id = f"SMOKE-{uuid4().hex[:12]}"
    timestamp = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).isoformat(timespec="seconds")

    row = [test_id, "PASS", timestamp]

    print("Starting Google Sheets smoke test.")

    appended = sheet.append(
        "Integration_Test!A1:C1000",
        [row],
    )

    print(f"API reported appended rows: {appended}")

    saved_rows = sheet.read("Integration_Test!A1:C1000")

    matches = [
        item for item in saved_rows
        if item and str(item[0]).strip() == test_id
    ]

    if not matches:
        raise RuntimeError(
            "Google Sheets smoke test failed: "
            "test row was not found after append."
        )

    saved = matches[0]

    if len(saved) < 3 or saved[1] != "PASS":
        raise RuntimeError(
            "Google Sheets smoke test failed: "
            "readback values do not match."
        )

    print("Google Sheets smoke test PASSED.")
    print(f"Test ID: {test_id}")
    print("Readback: successful.")


if __name__ == "__main__":
    main()
