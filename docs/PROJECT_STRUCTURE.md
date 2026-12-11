# Project Structure

Top-level layout of the repository and the `alibi/` package. Moved from the repository README.

```
alibi/
  config.py                # pydantic-settings (ALIBI_ prefix)
  cli.py                   # Click CLI entry point (lt command)
  commands/                # CLI command modules (10 modules, 60+ commands)
  services/                # Service layer (13 facades + events + 4 subscribers)
  api/routers/             # FastAPI REST API (19 routers, ~107 endpoints)
  web/                     # Web UI (single-page application)
  mcp/                     # MCP server (25 tools)
  telegram/                # Telegram bot — thin API client (13 handlers + api_client/keystore/spool)
  extraction/              # 3-stage pipeline: OCR, heuristic parser, LLM structurer
  processing/              # Pipeline orchestration, folder routing, image optimizer
  atoms/                   # Atom parsing from extraction data
  clouds/                  # Cloud formation, collapse, split payment detection
  identities/              # Vendor identity resolution and matching
  enrichment/              # Product enrichment cascade (8 tiers)
  analytics/               # Spending, subscriptions, anomalies, nutrition, price factors
  normalizers/             # Pure functions: vendors, numbers, units, dates, tax
  refiners/                # Per-type refiners: purchase, invoice, warranty, contract
  predictions/             # MindsDB predictors (spending forecast, category classifier)
  masking/                 # 5-tier data masking (T0-T4) for privacy-controlled disclosure
  anonymization/           # 3-level anonymization export
  annotations/             # Open-ended metadata on entities (tags, notes, attributes)
  budgets/                 # Budget scenarios with category hierarchies
  matching/                # Duplicate detection (hash, perceptual, fuzzy)
  backup.py                # Database backup and restore with checksums
  maintenance/             # Learning aggregation, template reliability
  db/                      # SQLite schema (generated from migrations), connection, migrations (002-044)
  daemon/                  # File watcher + enrichment scheduler
  i18n/                    # Multi-language support
  auth/                    # API key generation and validation (PBKDF2+salt)
tests/                     # ~4950 tests
data/                      # Runtime data (gitignored; incl. explore/ Datasette snapshot)
docs/                      # Architecture docs and ADRs
datasette/                 # Datasette explorer metadata (canned queries)
scripts/                   # Ops scripts (datasette snapshot/run/refresh, etc.)
docker/                    # Container run helpers (thin Telegram bot)
```
