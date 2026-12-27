"""Local helper for Kite daily login and safe GitHub-secret update.

Never run this in GitHub Actions. Run locally on a trusted machine.
Requires KITE_API_KEY and KITE_API_SECRET in the local environment, plus
GitHub CLI (`gh`) authenticated to the target repository.

Commands:
  python -m swing.integrations.kite_auth --login-url
  python -m swing.integrations.kite_auth --exchange-and-save

The request token is prompted with getpass and is not echoed or logged.
The access token is piped directly to `gh secret set`; it is never printed.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import subprocess
import sys
import requests

REPO = "sairambandaru/daily_scan"
TOKEN_URL = "https://api.kite.trade/session/token"
LOGIN_URL = "https://kite.zerodha.com/connect/login?v=3&api_key={}"


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--login-url", action="store_true")
    group.add_argument("--exchange-and-save", action="store_true")
    args = parser.parse_args()

    api_key = os.getenv("KITE_API_KEY", "").strip()
    api_secret = os.getenv("KITE_API_SECRET", "").strip()
    if not api_key:
        print("Set KITE_API_KEY in your local environment.", file=sys.stderr)
        return 2

    if args.login_url:
        print(LOGIN_URL.format(api_key))
        return 0

    if not api_secret:
        print("Set KITE_API_SECRET in your local environment.", file=sys.stderr)
        return 2

    request_token = getpass.getpass("Paste the one-time Kite request_token: ").strip()
    if not request_token:
        print("No request token supplied.", file=sys.stderr)
        return 2

    checksum = hashlib.sha256(
        f"{api_key}{request_token}{api_secret}".encode("utf-8")
    ).hexdigest()

    response = requests.post(
        TOKEN_URL,
        data={
            "api_key": api_key,
            "request_token": request_token,
            "checksum": checksum,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success" or not payload.get("data", {}).get("access_token"):
        print("Kite token exchange failed; inspect the Kite developer console.", file=sys.stderr)
        return 1

    access_token = payload["data"]["access_token"]
    # Pipe directly to GitHub CLI; never echo the token to stdout or logs.
    result = subprocess.run(
        ["gh", "secret", "set", "KITE_ACCESS_TOKEN", "--repo", REPO],
        input=access_token,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        print("Could not update GitHub secret. Ensure gh is installed and authenticated.", file=sys.stderr)
        return result.returncode
    print("KITE_ACCESS_TOKEN updated in GitHub Secrets. Token value was not displayed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
