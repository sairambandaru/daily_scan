# NSE End-of-Day (EOD) Stock Scanner via GitHub Actions & Telegram

Runs Monday–Friday at **4:30 PM IST** (`11:00 UTC`) on GitHub Actions, fetches 2 years of daily OHLCV data from `yfinance`, checks whether the Indian market traded today via `^NSEI`, evaluates technical signals, and posts a single consolidated alert (or heartbeat) to Telegram.

---

## 1. Create a Telegram Bot & Get Your Chat ID

1. Open Telegram and search for **@BotFather**.
2. Send `/newbot` and follow the prompts to name your bot.
3. Copy the **HTTP API Token** (`TELEGRAM_BOT_TOKEN`).
4. Start a chat with your new bot (or add it to a private channel/group and send a message there).
5. Get your `TELEGRAM_CHAT_ID`:
   - For a personal chat: message **@userinfobot** or visit:
     `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`
     and read `"chat":{"id": ...}` from the JSON response.
   - For a private channel: forward a message from the channel to **@userinfobot** or check `getUpdates` (`-100...` ID).

---

## 2. Add GitHub Secrets

1. Push this repository to GitHub.
2. Go to your repository on GitHub: **Settings → Secrets and variables → Actions**.
3. Click **New repository secret** and add both:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`

---

## 3. Customize `config.yaml`

Edit `config.yaml` to add or remove NSE symbols (always keep the `.NS` suffix):

- **`compounders`**: Evaluated for 50-DMA pullback bounces above an upward-sloping 200-DMA (`Close > DMA_200`, `DMA_200 > DMA_200[-6]`, `Low <= DMA_50 * 1.01`, `Close >= DMA_50 * 0.99`, and `Close > Open`).
- **`cyclicals_psu`**: Evaluated for weakness below `DMA_200`:
  - **WARNING**: `Close < DMA_200` for **1–9** consecutive sessions.
  - **SELL**: `Close < DMA_200` for **10+** consecutive sessions (includes a reminder to review your **₹1.25 Lakh** annual LTCG tax-free harvesting limit per PAN for holdings >12 months).

---

## 4. Test Manually

1. Go to the **Actions** tab in your GitHub repository.
2. Select **NSE Daily EOD Scanner**.
3. Click **Run workflow** (`workflow_dispatch`) and inspect the logs.

> **Disclaimer:** This scanner is for informational and educational purposes only and does not constitute investment, financial, or tax advice.
