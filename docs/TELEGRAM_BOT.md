# Telegram Bot

The Telegram bot provides mobile document capture and conversational queries. It
is a **thin HTTP client of the API**: it owns no DB, Ollama, or pipeline code and
forwards every request to the host API (`lt serve`, :3100) over httpx. This lets
it run isolated in a container today and move to a remote VPS later with a
one-line `ALIBI_API_URL` change.

Recommended (containerised, single poller):

```bash
# Requires TELEGRAM_BOT_TOKEN (+ optional ALIBI_TELEGRAM_ALLOWED_USERS) in .env.
./docker/run-telegram-bot.sh up        # build + start the OrbStack container
./docker/run-telegram-bot.sh logs      # tail
```

The container (`docker-compose.telegram.yml`, `Dockerfile.telegram`) reaches the
host API via `host.docker.internal:3100` and persists its keystore + offline
spool on a mounted `/data` volume. For local dev without the container you can
still run it in-process, but it is gated behind `--force` to prevent two pollers
on one token (`uv sync --extra telegram` then `uv run lt telegram start --force`).

**Auth (per-user attribution):** each Telegram user links their Alibi account
once with `/link <mnemonic-api-key>`; the bot stores `{telegram_id → API key}`
in its keystore and sends it as `X-API-Key` so the API resolves the right user.

**Offline resilience:** an upload that arrives while the API is briefly
unreachable (e.g. a boot-order race) is spooled to disk and processed
automatically when the API returns — no message is lost.

**Document capture** -- send a photo or file to the bot, or use a type command first:

| Command | Description |
|---------|-------------|
| `/receipt` | Next upload is a receipt |
| `/invoice` | Next upload is an invoice |
| `/warranty` | Next upload is a warranty document |
| (send photo) | Auto-detect document type |

**Queries and corrections:**

| Command | Description |
|---------|-------------|
| `/expenses [N]` | Recent transactions (default: 10) |
| `/summary [period]` | Spending summary (week/month/year) |
| `/find <query>` | Search facts by vendor or item |
| `/fix` | Correct a fact (reply to a bot message) |
| `/merge` | Merge duplicate vendors |
| `/tag <key> <value>` | Add annotation to a fact |
| `/untag <key>` | Remove annotation |

**Enrichment and management:**

| Command | Description |
|---------|-------------|
| `/enrich` | Review pending enrichment items |
| `/scan` | Scan a barcode from a photo |
| `/barcode` | Manual barcode entry |
| `/lineitem` | Edit a line item |
| `/budget` | Budget management |
| `/language` | Set preferred language |
| `/help` | List all commands |

**Locations.** After an upload the bot accepts a Google Maps link (or `/map [fact_id] <link>`, `/skip` to pass) and stores it on that purchase. A share link often names the place without coordinates; with `ALIBI_GEOCODE_ENABLED=true` and `ALIBI_MAPS_API_KEY` set, the API geocodes the place name and address with the Google Geocoding API and records `coords_source` and Google's precision (`location_type`). `lt maintain geocode-locations` fills locations stored earlier. The point belongs to the purchase, not to the vendor: a new business can open at the same address.

The bot supports multi-user mode -- each Telegram user can be linked to an alibi user account via `/link`.

**Security: restrict bot access** to your family by setting allowed Telegram user IDs:

```bash
# Find your Telegram user ID by messaging @userinfobot
export ALIBI_TELEGRAM_ALLOWED_USERS=123456789,987654321
```

When set, the bot silently ignores messages from all other users. **Strongly recommended** for any internet-facing bot.
